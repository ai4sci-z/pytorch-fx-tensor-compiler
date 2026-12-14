"""Real Qwen2.5 weight and activation validation for the residual norm path."""
import json
import torch
import torch._dynamo
import triton
from transformers import AutoModelForCausalLM
from minicompiler import MiniCompiler

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def block(x, residual, weight, eps=1e-6):
    y = x + residual
    variance = y.float().square().mean(dim=-1, keepdim=True)
    z = y * torch.rsqrt(variance + eps).to(y.dtype)
    return z * weight


def main():
    torch._dynamo.config.recompile_limit = 64
    torch.manual_seed(5)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype="auto").to("cuda").eval()
    layer = model.model.layers[0]
    tokens = torch.randint(0, model.config.vocab_size, (1, 1024), device="cuda")
    with torch.no_grad():
        hidden = model.model.embed_tokens(tokens).reshape(1024, -1).contiguous()
        residual = layer.mlp(layer.post_attention_layernorm(hidden)).contiguous()
        weight = layer.input_layernorm.weight.contiguous()
        native = torch.compile(block, dynamic=False)
        backend = MiniCompiler()
        mini = torch.compile(block, backend=backend, dynamic=False)
        results=[]
        for rows in (1,8,32,128,512,1024):
            args=(hidden[:rows].contiguous(),residual[:rows].contiguous(),weight)
            ref=block(*args)
            candidate=mini(*args)
            baseline=native(*args)
            torch.testing.assert_close(candidate,ref,rtol=.02,atol=.125)
            torch.testing.assert_close(baseline,ref,rtol=.02,atol=.125)
            absolute=(candidate-ref).abs().float()
            times={"inductor_ms":triton.testing.do_bench_cudagraph(lambda:native(*args),rep=100),
                   "mini_ms":triton.testing.do_bench_cudagraph(lambda:mini(*args),rep=100)}
            results.append({"rows":rows,"speedup":round(times["inductor_ms"]/times["mini_ms"],4),
                "max_abs_error":round(absolute.max().item(),6),"mean_abs_error":round(absolute.mean().item(),8),
                **{k:round(v,6) for k,v in times.items()}})
        print(json.dumps({"model":MODEL,"revision":REVISION,"layer":0,
            "source":"real checkpoint weights and embedding/MLP-derived activations; residual+RMSNorm microblock",
            "matched":backend.matched,"fallback":backend.fallback,"results":results},indent=2))


if __name__=="__main__":
    main()
