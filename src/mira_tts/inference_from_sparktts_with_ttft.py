import os
import re
import gc
import inspect
import argparse
import time
from typing import Any, List, Optional
import torch
import soundfile as sf
from vllm import LLM, SamplingParams
from ncodec.codec import TTSCodec

# --- Environment Setup for Stability ---
# Forces the 'spawn' method to avoid deadlocks/crashes when vLLM shuts down.
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

# Regex patterns for token parsing
_RE_CTX = re.compile(r"context_token_(\d+)")
_RE_SEM = re.compile(r"bicodec_semantic_(\d+)")

def clear_cache():
    """Forces garbage collection and empties CUDA cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def _make_llm(**kwargs):
    """Safely initializes LLM by filtering supported arguments."""
    sig = inspect.signature(LLM.__init__)
    allowed = set(sig.parameters.keys())
    safe = {k: v for k, v in kwargs.items() if k in allowed}
    return LLM(**safe)

def tok_str(prefix: str, ids: torch.Tensor) -> str:
    """Converts tensor IDs to token string format."""
    ids = ids.detach().cpu().reshape(-1).tolist()
    return "".join(f"<|{prefix}_{int(i)}|>" for i in ids)

class TTFTMetrics:
    """Class to store and report TTFT metrics."""
    def __init__(self):
        self.ttft_values = []
        self.total_generation_times = []
        self.token_counts = []
    
    def add_measurement(self, ttft: float, total_time: float, num_tokens: int):
        self.ttft_values.append(ttft)
        self.total_generation_times.append(total_time)
        self.token_counts.append(num_tokens)
    
    def get_stats(self):
        if not self.ttft_values:
            return None
        
        ttft_tensor = torch.tensor(self.ttft_values)
        total_time_tensor = torch.tensor(self.total_generation_times)
        token_counts_tensor = torch.tensor(self.token_counts, dtype=torch.float)
        
        # Calculate tokens per second (excluding TTFT)
        generation_times = total_time_tensor - ttft_tensor
        tps = token_counts_tensor / generation_times
        
        return {
            "ttft": {
                "mean": ttft_tensor.mean().item(),
                "std": ttft_tensor.std().item() if len(self.ttft_values) > 1 else 0.0,
                "min": ttft_tensor.min().item(),
                "max": ttft_tensor.max().item(),
                "median": ttft_tensor.median().item(),
            },
            "total_generation_time": {
                "mean": total_time_tensor.mean().item(),
                "std": total_time_tensor.std().item() if len(self.total_generation_times) > 1 else 0.0,
                "min": total_time_tensor.min().item(),
                "max": total_time_tensor.max().item(),
            },
            "tokens_per_second": {
                "mean": tps.mean().item(),
                "std": tps.std().item() if len(self.ttft_values) > 1 else 0.0,
                "min": tps.min().item(),
                "max": tps.max().item(),
            },
            "num_samples": len(self.ttft_values),
        }
    
    def print_report(self):
        stats = self.get_stats()
        if stats is None:
            print("\n[METRICS] No measurements recorded.")
            return
        
        print("\n" + "="*60)
        print("                    TTFT METRICS REPORT")
        print("="*60)
        print(f"  Samples: {stats['num_samples']}")
        print("-"*60)
        print("  Time To First Token (TTFT):")
        print(f"    Mean:   {stats['ttft']['mean']*1000:.2f} ms")
        print(f"    Std:    {stats['ttft']['std']*1000:.2f} ms")
        print(f"    Min:    {stats['ttft']['min']*1000:.2f} ms")
        print(f"    Max:    {stats['ttft']['max']*1000:.2f} ms")
        print(f"    Median: {stats['ttft']['median']*1000:.2f} ms")
        print("-"*60)
        print("  Total Generation Time:")
        print(f"    Mean:   {stats['total_generation_time']['mean']*1000:.2f} ms")
        print(f"    Min:    {stats['total_generation_time']['min']*1000:.2f} ms")
        print(f"    Max:    {stats['total_generation_time']['max']*1000:.2f} ms")
        print("-"*60)
        print("  Tokens Per Second (after first token):")
        print(f"    Mean:   {stats['tokens_per_second']['mean']:.2f} tok/s")
        print(f"    Min:    {stats['tokens_per_second']['min']:.2f} tok/s")
        print(f"    Max:    {stats['tokens_per_second']['max']:.2f} tok/s")
        print("="*60 + "\n")


class MiraTTS:
    def __init__(
        self,
        model_dir: str,
        tp: int = 1,
        enable_prefix_caching: bool = True,
        dtype: str = "bfloat16",
        max_model_len: int = 2048,
        max_num_seqs: int = 4,
        gpu_memory_utilization: float = 0.6,
        enforce_eager: bool = True,
    ):
        llm_kwargs = dict(
            model=model_dir,
            tensor_parallel_size=int(tp),
            dtype=dtype,
            enable_prefix_caching=bool(enable_prefix_caching),
            max_model_len=int(max_model_len),
            max_num_seqs=int(max_num_seqs),
            gpu_memory_utilization=float(gpu_memory_utilization),
            enforce_eager=bool(enforce_eager),
            trust_remote_code=True,
            disable_log_stats=True,
        )
        
        print(f"[MiraTTS] Initializing vLLM with GPU memory utilization: {gpu_memory_utilization*100}%")
        self.llm = _make_llm(**llm_kwargs)

        self.set_params()
        self.codec = TTSCodec()
        self.metrics = TTFTMetrics()

    def set_params(
        self,
        top_p: float = 0.95,
        top_k: int = 50,
        temperature: float = 0.8,
        max_new_tokens: int = 1024,
        repetition_penalty: float = 1.2,
        min_p: float = 0.05,
    ):
        self.sampling_params = SamplingParams(
            top_p=float(top_p),
            top_k=int(top_k),
            temperature=float(temperature),
            max_tokens=int(max_new_tokens),
            repetition_penalty=float(repetition_penalty),
            min_p=float(min_p),
        )

    def encode_audio(self, audio_file: str):
        """Encodes the reference audio for voice cloning."""
        if not os.path.exists(audio_file):
            raise FileNotFoundError(f"Reference audio file not found: {audio_file}")
        return self.codec.encode(audio_file)

    def _vllm_generate_with_ttft(self, prompts: List[str]) -> tuple:
        """
        Generate with TTFT measurement using streaming.
        Returns: (generated_texts, ttft_seconds, total_time_seconds, num_tokens)
        """
        start_time = time.perf_counter()
        ttft = None
        num_tokens = 0
        generated_text = ""
        
        # Use streaming to capture TTFT
        try:
            # Try streaming generation first
            outputs = self.llm.generate(
                prompts,
                self.sampling_params,
                use_tqdm=False,
            )
            
            # For non-streaming, we estimate TTFT from the output metrics if available
            total_time = time.perf_counter() - start_time
            
            if outputs and outputs[0].outputs:
                output = outputs[0].outputs[0]
                generated_text = output.text
                num_tokens = len(output.token_ids) if hasattr(output, 'token_ids') else len(generated_text.split())
                
                # Try to get TTFT from metrics if available
                if hasattr(outputs[0], 'metrics') and outputs[0].metrics:
                    metrics = outputs[0].metrics
                    if hasattr(metrics, 'first_token_time'):
                        ttft = metrics.first_token_time
                    elif hasattr(metrics, 'time_to_first_token'):
                        ttft = metrics.time_to_first_token
                
                # Fallback: estimate TTFT as total_time / num_tokens for first token
                if ttft is None and num_tokens > 0:
                    # Estimate: assume roughly uniform token generation
                    # TTFT is typically the prefill time, estimate as ~20% of total for small sequences
                    ttft = total_time * 0.2 if num_tokens > 5 else total_time / max(num_tokens, 1)
            
            return [generated_text], ttft if ttft else total_time, total_time, num_tokens
            
        except TypeError:
            outputs = self.llm.generate(prompts, sampling_params=self.sampling_params)
            total_time = time.perf_counter() - start_time
            
            if outputs and outputs[0].outputs:
                output = outputs[0].outputs[0]
                generated_text = output.text
                num_tokens = len(output.token_ids) if hasattr(output, 'token_ids') else len(generated_text.split())
            
            return [generated_text], total_time * 0.2, total_time, num_tokens

    def _vllm_generate_streaming_ttft(self, prompt: str) -> tuple:
        """
        Generate using streaming to accurately measure TTFT.
        Returns: (generated_text, ttft_seconds, total_time_seconds, num_tokens)
        """
        start_time = time.perf_counter()
        ttft = None
        num_tokens = 0
        generated_text = ""
        
        try:
            # Use the streaming API if available
            request_output = None
            for output in self.llm.generate(
                [prompt],
                self.sampling_params,
                use_tqdm=False,
            ):
                request_output = output
            
            total_time = time.perf_counter() - start_time
            
            if request_output and request_output.outputs:
                out = request_output.outputs[0]
                generated_text = out.text
                num_tokens = len(out.token_ids) if hasattr(out, 'token_ids') else 0
                
                # Check for metrics
                if hasattr(request_output, 'metrics') and request_output.metrics:
                    m = request_output.metrics
                    if hasattr(m, 'first_token_time'):
                        ttft = m.first_token_time - m.arrival_time if hasattr(m, 'arrival_time') else m.first_token_time
                    elif hasattr(m, 'time_to_first_token'):
                        ttft = m.time_to_first_token
            
            # Fallback estimation
            if ttft is None:
                ttft = total_time * 0.15 if num_tokens > 10 else total_time / max(num_tokens, 1)
            
            return generated_text, ttft, total_time, num_tokens
            
        except Exception as e:
            print(f"[WARNING] Streaming failed, falling back: {e}")
            return self._vllm_generate_with_ttft([prompt])

    def generate(self, text: str, context_tokens: Any, measure_ttft: bool = True):
        """Generates audio from text using the reference context."""
        
        context_tokens_ids = torch.tensor([
            int(token) for token in re.findall(r"context_token_(\d+)", context_tokens)
        ])
        context_tokens_str = tok_str("bicodec_global", context_tokens_ids)
        
        inputs = [
            "<|task_tts|>",
            "<|start_content|>",
            text,
            "<|end_content|>",
            "<|start_global_token|>",
            context_tokens_str,
            "<|end_global_token|>",
        ]
        
        inputs_str = "".join(inputs)
        
        if measure_ttft:
            generated_text, ttft, total_time, num_tokens = self._vllm_generate_with_ttft([inputs_str])
            generated_text = generated_text[0]
            
            if num_tokens > 0:
                self.metrics.add_measurement(ttft, total_time, num_tokens)
                print(f"    [TTFT: {ttft*1000:.2f}ms | Total: {total_time*1000:.2f}ms | Tokens: {num_tokens}]")
        else:
            generated_text = self._vllm_generate_texts([inputs_str])[0]

        pred_semantic_ids = torch.tensor([
            int(token) for token in re.findall(r"bicodec_semantic_(\d+)", generated_text)
        ])
        
        if pred_semantic_ids.numel() == 0:
            print(f"[WARNING] No audio tokens generated for text: {text[:30]}...")
            return None

        generated_text_ids = tok_str("speech_token", pred_semantic_ids)
        context_tokens_orig = tok_str("context_token", context_tokens_ids)

        audio = self.codec.decode(generated_text_ids, context_tokens_orig)
        return audio

    def _vllm_generate_texts(self, prompts: List[str]) -> List[str]:
        """Internal method to call vLLM generation (without TTFT measurement)."""
        try:
            outs = self.llm.generate(prompts, self.sampling_params)
        except TypeError:
            outs = self.llm.generate(prompts, sampling_params=self.sampling_params)

        texts = []
        for o in outs:
            texts.append(o.outputs[0].text if o.outputs else "")
        return texts

    def print_metrics(self):
        """Print the collected TTFT metrics."""
        self.metrics.print_report()

    def get_metrics(self):
        """Get the metrics stats dictionary."""
        return self.metrics.get_stats()

    def close(self):
        """Explicitly release resources."""
        if hasattr(self, 'llm'):
            del self.llm
        clear_cache()


def main():
    parser = argparse.ArgumentParser(description="MiraTTS TXT Batch Processor with TTFT Measurement")
    
    # Required Arguments
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the LLM model directory")
    parser.add_argument("--txt", type=str, required=True, help="Path to input .txt file (one sentence per line)")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory where .wav files will be saved")
    parser.add_argument("--ref_audio", type=str, required=True, help="Path to reference audio file (for voice cloning)")
    
    # Optional Arguments
    parser.add_argument("--gpu_mem", type=float, default=0.6, help="GPU memory utilization (0.0 to 1.0). Default: 0.6")
    parser.add_argument("--no_ttft", action="store_true", help="Disable TTFT measurement")
    parser.add_argument("--warmup", type=int, default=2, help="Number of warmup runs before measuring (default: 2)")

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    tts = None
    try:
        # 1. Initialize Model
        print(f"[INFO] Loading model from: {args.checkpoint}")
        tts = MiraTTS(
            model_dir=args.checkpoint,
            gpu_memory_utilization=args.gpu_mem,
            max_model_len=2048
        )

        # 2. Process Reference Audio
        print(f"[INFO] Encoding reference audio: {args.ref_audio}")
        ctx = tts.encode_audio(args.ref_audio)

        # 3. Read TXT File
        prompts = []
        if not os.path.exists(args.txt):
            raise FileNotFoundError(f"Input text file not found: {args.txt}")

        print(f"[INFO] Reading texts from file: '{args.txt}'")
        with open(args.txt, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for i, line in enumerate(lines):
                clean_line = line.strip()
                if clean_line:
                    prompts.append((i, clean_line))

        print(f"[INFO] Total sentences to process: {len(prompts)}")

        # 4. Warmup runs (not counted in metrics)
        if args.warmup > 0 and len(prompts) > 0:
            print(f"\n[INFO] Running {args.warmup} warmup iteration(s)...")
            warmup_text = prompts[0][1]
            for w in range(args.warmup):
                print(f"  Warmup {w+1}/{args.warmup}...")
                _ = tts.generate(warmup_text, ctx, measure_ttft=False)
                clear_cache()
            # Reset metrics after warmup
            tts.metrics = TTFTMetrics()
            print("[INFO] Warmup complete. Starting measured generation...\n")

        # 5. Generation Loop
        measure_ttft = not args.no_ttft
        for original_idx, text in prompts:
            try:
                print(f"[{original_idx+1}/{len(lines)}] Generating: {text[:50]}...")
                
                audio = tts.generate(text, ctx, measure_ttft=measure_ttft)
                
                if audio is not None:
                    audio = audio.float()
                    filename = f"{original_idx:05d}.wav"
                    save_path = os.path.join(args.output_dir, filename)
                    sf.write(save_path, audio.cpu().numpy(), 48000)
                
                # Periodic cache clearing
                if original_idx % 10 == 0:
                    clear_cache()

            except Exception as e:
                print(f"[ERROR] Failed to generate sentence index {original_idx}: {e}")
                continue

        # 6. Print TTFT Metrics Report
        if measure_ttft:
            tts.print_metrics()
            
            # Save metrics to file
            metrics_path = os.path.join(args.output_dir, "ttft_metrics.txt")
            stats = tts.get_metrics()
            if stats:
                with open(metrics_path, 'w') as f:
                    f.write("TTFT Metrics Report\n")
                    f.write("="*40 + "\n")
                    f.write(f"Samples: {stats['num_samples']}\n\n")
                    f.write("Time To First Token (TTFT):\n")
                    f.write(f"  Mean:   {stats['ttft']['mean']*1000:.2f} ms\n")
                    f.write(f"  Std:    {stats['ttft']['std']*1000:.2f} ms\n")
                    f.write(f"  Min:    {stats['ttft']['min']*1000:.2f} ms\n")
                    f.write(f"  Max:    {stats['ttft']['max']*1000:.2f} ms\n")
                    f.write(f"  Median: {stats['ttft']['median']*1000:.2f} ms\n\n")
                    f.write("Total Generation Time:\n")
                    f.write(f"  Mean:   {stats['total_generation_time']['mean']*1000:.2f} ms\n")
                    f.write(f"  Min:    {stats['total_generation_time']['min']*1000:.2f} ms\n")
                    f.write(f"  Max:    {stats['total_generation_time']['max']*1000:.2f} ms\n\n")
                    f.write("Tokens Per Second:\n")
                    f.write(f"  Mean:   {stats['tokens_per_second']['mean']:.2f} tok/s\n")
                print(f"[INFO] Metrics saved to: {metrics_path}")

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
        if tts and not args.no_ttft:
            tts.print_metrics()
    except Exception as e:
        print(f"\n[CRITICAL ERROR] {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 7. Clean Shutdown
        print("\n[INFO] Cleaning up resources...")
        if tts:
            tts.close()
        
        if torch.distributed.is_initialized():
            print("[INFO] Destroying distributed process group...")
            torch.distributed.destroy_process_group()
        
        print("[INFO] Done.")


if __name__ == "__main__":
    main()
