import argparse
import json
import os
import random
import statistics
import torch
import torch._dynamo
import triton
from transformers import AutoModelForCausalLM
from qwen_mlp_block import block, MODEL, REV
from subgraph_backend import SubgraphBackend

p=argparse.ArgumentParser()
p.add_argument("--gpu",type=int,required=True)
p.add_argument("--out",required=True)
a=p.parse_args()
assert os.environ.get("CUDA_VISIBLE_DEVICES")==str(a.gpu)
torch._dynamo.config.recompile_limit=64
torch.manual_seed(5)
random.seed(17+a.gpu)
m=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,dtype="auto").to("cuda").eval()
layer=m.model.layers[0]
tokens=torch.randint(0,m.config.vocab_size,(1,1024),device="cuda")
with torch.no_grad():
    h=m.model.embed_tokens(tokens).reshape(1024,-1).contiguous()
    r=layer.mlp(layer.post_attention_layernorm(h)).contiguous()
    params=(layer.input_layernorm.weight.contiguous(),layer.mlp.gate_proj.weight.contiguous(),
            layer.mlp.up_proj.weight.contiguous(),layer.mlp.down_proj.weight.contiguous())
    backend=SubgraphBackend()
    mini=torch.compile(block,backend=backend,dynamic=False)
    native=torch.compile(block,backend="inductor",dynamic=False)
    rows_out=[]
    for rows in (1,8,32,128,512,1024):
        inputs=(h[:rows].contiguous(),r[:rows].contiguous(),*params)
        ref=block(*inputs)
        got=mini(*inputs)
        base=native(*inputs)
        if rows in (1,8,32,1024):
            torch.testing.assert_close(got,ref,rtol=.02,atol=.125)
        else:
            torch.testing.assert_close(got,base,rtol=.02,atol=.125)
        calls={"mini":lambda:mini(*inputs),"inductor":lambda:native(*inputs)}
        samples={k:[] for k in calls}
        for _ in range(5):
            order=list(calls)
            random.shuffle(order)
            for name in order:
                samples[name].append(triton.testing.do_bench_cudagraph(calls[name],rep=50))
        median={k:statistics.median(v) for k,v in samples.items()}
        rows_out.append({"rows":rows,"median_ms":{k:round(v,6) for k,v in median.items()},
                         "speedup":round(median["inductor"]/median["mini"],4),
                         "samples_ms":{k:[round(x,6) for x in v] for k,v in samples.items()}})
record={"gpu":a.gpu,"model":MODEL,"revision":REV,"block":"first-layer residual norm + full MLP",
        "rewritten":backend.rewritten,"fallback":backend.fallback,"results":rows_out}
with open(a.out,"w") as f:json.dump(record,f,indent=2)
print(f"GPU {a.gpu}: completed {len(rows_out)} shapes")
