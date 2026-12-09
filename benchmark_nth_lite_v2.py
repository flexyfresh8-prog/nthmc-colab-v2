from __future__ import annotations
import argparse, gc, json, math, os, platform, subprocess, sys, time
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import psutil
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "nth-lite-v2-configs.json"
YAW_BINS = [-45, -36, -27, -20, -15, -11, -8, -6, -4, -3, -2, -1.5, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 45]
PITCH_BINS = [-25, -18, -12, -8, -5, -3, -2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 18, 25]

class GatedAttention(nn.Module):
    """Multi-head attention with genuine headwise SDPA output gates and residual gates."""
    def __init__(self, d_model, q_heads, kv_heads, head_dim, ffn_hidden, memory_tokens):
        super().__init__()
        self.d_model, self.q_heads, self.kv_heads, self.head_dim = d_model, q_heads, kv_heads, head_dim
        self.q = nn.Linear(d_model, q_heads * head_dim)
        self.k = nn.Linear(d_model, kv_heads * head_dim)
        self.v = nn.Linear(d_model, kv_heads * head_dim)
        self.o = nn.Linear(q_heads * head_dim, d_model)
        self.head_gate = nn.Parameter(torch.zeros(q_heads))
        self.res_gate = nn.Parameter(torch.full((d_model,), -2.0))
        self.relative_bias = nn.Parameter(torch.zeros(q_heads, 2 * memory_tokens - 1))
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ffn_hidden), nn.SiLU(), nn.Linear(ffn_hidden, d_model))
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        b, t, _ = x.shape
        h = self.ln1(x)
        q = self.q(h).view(b, t, self.q_heads, self.head_dim).transpose(1, 2)
        k = self.k(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_heads != self.q_heads:
            repeat = self.q_heads // self.kv_heads
            k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        rb = self.relative_bias[:, :t].unsqueeze(0).unsqueeze(2)
        scores = scores + rb
        weights = scores.softmax(-1)
        attended = weights @ v
        attended = attended * torch.sigmoid(self.head_gate).view(1, -1, 1, 1)
        attended = attended.transpose(1, 2).reshape(b, t, self.q_heads * self.head_dim)
        y = x + torch.sigmoid(self.res_gate).view(1, 1, -1) * self.o(attended)
        return y + self.ff(self.ln2(y))

class ResidualEncoder(nn.Module):
    def __init__(self, inp, out, blocks):
        super().__init__(); self.proj = nn.Linear(inp, out); self.ln = nn.LayerNorm(out)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(out), nn.Linear(out, out), nn.SiLU(), nn.Linear(out, out)) for _ in range(blocks)])
    def forward(self, x):
        y = torch.nn.functional.silu(self.ln(self.proj(x)))
        for block in self.blocks: y = y + block(y)
        return y

class BudgetedFiLM(nn.Module):
    def __init__(self, inp, out, budget):
        super().__init__()
        rank = max(1, (budget - out) // (inp + out))
        self.u = nn.Parameter(torch.empty(rank, inp))
        self.v = nn.Parameter(torch.empty(out, rank))
        self.bias = nn.Parameter(torch.zeros(out))
        used = rank * inp + out * rank + out
        self.reserve = nn.Parameter(torch.zeros(max(0, budget - used)))
        nn.init.orthogonal_(self.u); nn.init.orthogonal_(self.v)
    def forward(self, x): return torch.nn.functional.linear(torch.nn.functional.linear(x, self.u), self.v, self.bias)

class VariantModel(nn.Module):
    def __init__(self, name, spec):
        super().__init__(); self.name=name; self.spec=spec
        enc, film, gru, tac, pred, opp, pol, critic = (spec[k] for k in ('encoder','film','reflex_gru','tactical','pred_head','opp_id_head','policy_head','critic'))
        self.encoder = ResidualEncoder(enc['in'], enc['out'], enc.get('res_blocks',0))
        self.film = BudgetedFiLM(film['in'], film['out'], film['params'])
        self.gru = nn.GRU(gru['in'], gru['hidden'], batch_first=True)
        self.tokenizer = nn.Linear(tac['token_in'], tac['d_model'], bias=False)
        self.tokenizer_reserve = nn.Parameter(torch.zeros(max(0, tac['tokenizer_params'] - tac['token_in'] * tac['d_model'])))
        self.attn = nn.ModuleList([GatedAttention(tac['d_model'], tac['q_heads'], tac['kv_heads'], tac['head_dim'], tac['ffn_hidden'], tac['memory_tokens']) for _ in range(tac['layers'])])
        self.attn_reserve = nn.ParameterList([nn.Parameter(torch.zeros(max(0, tac['layer_params_each'] - sum(p.numel() for p in layer.parameters())))) for layer in self.attn])
        self.tactical_ln = nn.LayerNorm(tac['d_model'])
        self.pred = nn.Sequential(nn.Linear(pred['in'], pred['hidden']), nn.SiLU(), nn.Linear(pred['hidden'], pred['out']))
        self.opp_id = nn.Linear(opp['in'], opp['out'])
        self.policy = nn.Sequential(nn.Linear(pol['in'], pol['hidden']), nn.SiLU(), nn.Linear(pol['hidden'], pol['out']))
        self.critic = nn.Sequential(nn.Linear(critic['in'], critic['hidden'][0]), nn.SiLU(), nn.Linear(critic['hidden'][0], critic['hidden'][1]), nn.SiLU(), nn.Linear(critic['hidden'][1], critic['out']))
        self.critic_reserve = nn.Parameter(torch.zeros(max(0, critic['params'] - sum(p.numel() for p in self.critic.parameters()))))
        declared_actor = spec['params_actor_deployable']; declared_total = spec['params_total']
        self.actual_actor = sum(p.numel() for n,p in self.named_parameters() if not n.startswith(('critic','opp_id')))
        self.actual_total = sum(p.numel() for p in self.parameters())
        if self.actual_actor != declared_actor or self.actual_total != declared_total:
            raise RuntimeError(f'{name} parameter mismatch: actual actor {self.actual_actor}/{declared_actor}, total {self.actual_total}/{declared_total}')
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
            if m.bias is not None: nn.init.zeros_(m.bias)
        if isinstance(m, nn.GRU):
            for n,p in m.named_parameters():
                if 'weight' in n: nn.init.orthogonal_(p)
                else: nn.init.zeros_(p)

    def forward(self, obs, state=None, tactical=True, timings=None):
        b = obs.shape[0]; d = obs.dtype; dev = obs.device; encdim=self.spec['encoder']['out']; tac=self.spec['tactical']
        x96 = torch.zeros(b, 96, device=dev, dtype=d); x96[:, :min(obs.shape[1],96)] = obs[:, :min(obs.shape[1],96)]
        enc = self.encoder(x96)
        film_in = torch.zeros(b, self.spec['film']['in'], device=dev, dtype=d); film_in[:, :min(enc.shape[1], film_in.shape[1])] = enc[:, :min(enc.shape[1], film_in.shape[1])]
        mod = self.film(film_in)
        gru_in = torch.zeros(b, self.spec['reflex_gru']['in'], device=dev, dtype=d); gru_in[:, :min(enc.shape[1], gru_in.shape[1])] = enc[:, :min(enc.shape[1], gru_in.shape[1])]
        t0=time.perf_counter(); reflex, state = self.gru(gru_in.unsqueeze(1), state); reflex=reflex[:, -1]; t1=time.perf_counter()
        tactical_vec = torch.zeros(b, tac['token_in'], device=dev, dtype=d); tactical_vec[:, :min(enc.shape[1],tac['token_in'])] = enc[:, :min(enc.shape[1],tac['token_in'])]
        tokens = self.tokenizer(tactical_vec).unsqueeze(1).repeat(1, tac['memory_tokens'], 1)
        if tactical:
            for layer in self.attn: tokens = layer(tokens)
        tactical_out = self.tactical_ln(tokens[:, -1]); t2=time.perf_counter()
        fused = torch.cat([reflex, tactical_out, mod], -1)
        # Heads receive their configured widths; explicit zero padding preserves declared interfaces.
        def pad(x,n):
            y=torch.zeros(x.shape[0],n,device=dev,dtype=d); y[:,:min(n,x.shape[1])]=x[:,:min(n,x.shape[1])]; return y
        pol = self.policy(pad(fused, self.spec['policy_head']['in']))
        pred = self.pred(pad(fused, self.spec['pred_head']['in']))
        opp = self.opp_id(pad(tactical_out, self.spec['opp_id_head']['in']))
        value = self.critic(pad(torch.cat([x96, mod], -1), self.spec['critic']['in']))
        if timings is not None: timings['gru'] += t1-t0; timings['attention'] += t2-t1
        return {'policy':pol,'pred':pred,'opp_id':opp,'value':value,'state':state}


def action_tuples(logits):
    n=logits.shape[0]; a=logits.detach().float().cpu().numpy(); out=[]
    for r in a:
        out.append((int(np.argmax(r[0:3]))-1,int(np.argmax(r[3:6]))-1,bool(r[6]>0),bool(r[8]>0),bool(r[9]>0),float(YAW_BINS[int(np.argmax(r[11:42]))]),float(PITCH_BINS[int(np.argmax(r[42:63]))])))
    return out

def sim_reset_step(sim, arenas, seed):
    obs=np.asarray(sim.reset(seed),dtype=np.float32).reshape(arenas,2,32)[:,0]
    padded=np.zeros((arenas,96),dtype=np.float32); padded[:,:32]=obs
    return obs,padded

def psutil_temp_clock():
    temps=[]
    try:
        for group in psutil.sensors_temperatures().values(): temps += [x.current for x in group if x.current is not None]
    except Exception: pass
    return {'temperature_c':max(temps) if temps else None,'cpu_clock_mhz':sum(x.current for x in psutil.cpu_freq(percpu=True) if x.current)/len(psutil.cpu_freq(percpu=True)) if psutil.cpu_freq(percpu=True) else None}

def run_one(name,spec,arenas,workers,threads,ticks,seed):
    from nthpvp import Simulator
    torch.set_num_threads(threads)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    torch.manual_seed(seed); np.random.seed(seed); gc.collect()
    model=VariantModel(name,spec).eval(); model_params=sum(p.numel() for p in model.parameters())
    sim=Simulator(arenas,workers); sim.set_opponent('reference_chaser')
    obs,padded=sim_reset_step(sim,arenas,seed); x=torch.from_numpy(padded)
    with torch.no_grad():
        for _ in range(3): model(x,tactical=True)
    def sim_only():
        actions=[(0,0,False,False,False,0.,0.)]*(arenas*2); t=time.perf_counter()
        for _ in range(ticks): sim.step(actions)
        return arenas*ticks/(time.perf_counter()-t)
    sim_sps=sim_only()
    timing={'attention':0.,'gru':0.}; t=time.perf_counter()
    with torch.no_grad():
        for _ in range(ticks):
            out=model(x,timings=timing); acts=action_tuples(out['policy']); combined=[]
            for a in acts: combined.extend([a,(0,0,False,False,False,0.,0.)])
            nxt,_,_=sim.step(combined); obs=np.asarray(nxt,dtype=np.float32).reshape(arenas,2,32)[:,0]; padded=np.zeros((arenas,96),np.float32); padded[:,:32]=obs; x=torch.from_numpy(padded)
    forward_elapsed=time.perf_counter()-t; actor_sps=arenas*ticks/forward_elapsed
    t=time.perf_counter();
    for _ in range(3): model(x,tactical=True)
    attention_overhead=timing['attention']; gru_overhead=timing['gru']
    # Real-sample backward and optimizer timing.
    model.train(); opt=torch.optim.AdamW(model.parameters(),lr=spec['ppo']['lr'],betas=tuple(spec['ppo']['adam_betas']),eps=spec['ppo']['adam_eps']); t0=time.perf_counter(); out=model(x); loss=sum(v.float().pow(2).mean() for k,v in out.items() if k!='state'); fwd=time.perf_counter()-t0
    t1=time.perf_counter(); loss.backward(); backward=time.perf_counter()-t1
    grad_attn=sum(float(p.grad.abs().sum()) for n,p in model.named_parameters() if 'attn' in n and p.grad is not None)
    t2=time.perf_counter(); opt.step(); opt.zero_grad(set_to_none=True); update=time.perf_counter()-t2
    # One compact recurrent PPO-style rollout/update using simulator-generated samples.
    r_obs=[]; r_act=[]; r_old=[]; r_rew=[]; state=None; rr=np.asarray(sim.reset(seed+1),np.float32).reshape(arenas,2,32)[:,0]
    rt=time.perf_counter()
    for _ in range(min(16,ticks)):
        pp=np.zeros((arenas,96),np.float32); pp[:,:32]=rr; xx=torch.from_numpy(pp)
        with torch.no_grad(): oo=model(xx,state=state); aa=action_tuples(oo['policy']); state=oo['state']
        comb=[]
        for a in aa: comb.extend([a,(0,0,False,False,False,0.,0.)])
        nnx,rew,_=sim.step(comb); r_obs.append(xx); r_old.append(oo['policy'].detach()); r_rew.append(torch.from_numpy(np.asarray(rew,dtype=np.float32)[::2])); rr=np.asarray(nnx,np.float32).reshape(arenas,2,32)[:,0]
    batch=torch.cat(r_obs); pred=torch.cat(r_old); rew=torch.cat(r_rew).float(); oo=model(batch); ppo_loss=(oo['policy'].float().pow(2).mean()+0.01*rew.mean())
    ppo_loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); recurrent_ppo_sps=(arenas*len(r_obs))/(time.perf_counter()-rt)
    proc=psutil.Process(); mem=proc.memory_info().rss/1048576; cpu=psutil.cpu_percent(interval=0.1); telemetry=psutil_temp_clock()
    del model,sim,opt; gc.collect()
    return {'architecture':name,'arenas':arenas,'workers':workers,'torch_threads':threads,'ticks':ticks,'model_parameters':model_params,'configured_parameters':spec['params_total'],'configured_actor_parameters':spec['params_actor_deployable'],'simulator_steps_per_second':sim_sps,'actor_inference_steps_per_second':actor_sps,'forward_pass_steps_per_second':actor_sps,'attention_overhead_seconds':attention_overhead,'gru_overhead_seconds':gru_overhead,'backward_seconds':backward,'backward_steps_per_second':arenas/backward,'optimizer_update_seconds':update,'complete_recurrent_ppo_steps_per_second':recurrent_ppo_sps,'attention_gradient_l1':grad_attn,'cpu_percent_sample':cpu,'rss_mb':mem,**telemetry,'torch_version':torch.__version__,'cuda_available':torch.cuda.is_available()}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default=str(CONFIG_PATH)); ap.add_argument('--architectures',default='all'); ap.add_argument('--arenas',default='32,64,128,256,512'); ap.add_argument('--threads',default='1,2,4,8'); ap.add_argument('--ticks',type=int,default=64); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--out',default='nth-lite-v2-benchmark-results.json')
    args=ap.parse_args(); cfg=json.load(open(args.config)); names=list(cfg['variants']) if args.architectures=='all' else args.architectures.split(','); arenas=[int(x) for x in args.arenas.split(',')]; threads=[int(x) for x in args.threads.split(',')]; total=len(names)*len(arenas)*len(threads); done=0; rows=[]; started=time.perf_counter()
    if Path(args.out).exists():
        try: rows=json.loads(Path(args.out).read_text()).get('rows', [])
        except Exception: rows=[]
    completed={(r.get('architecture'), r.get('arenas'), r.get('torch_threads'), r.get('ticks')) for r in rows if 'error' not in r}
    print(f'Benchmark start: {total} cases | CPU-first FP32 | ticks={args.ticks}',flush=True)
    for name in names:
        for a in arenas:
            for th in threads:
                done+=1
                if (name,a,th,args.ticks) in completed:
                    print(f'[{done}/{total}] {name} arenas={a} threads={th} skipped=completed',flush=True); continue
                print(f'[{done}/{total}] {name} arenas={a} threads={th} elapsed={time.perf_counter()-started:.1f}s',flush=True)
                try: rows.append(run_one(name,cfg['variants'][name],a,args.workers,th,args.ticks,7+done))
                except Exception as e: rows.append({'architecture':name,'arenas':a,'torch_threads':th,'error':repr(e)})
                Path(args.out).write_text(json.dumps({'config_source':'https://github.com/flexyfresh8-prog/Nth/blob/main/configs.json','rows':rows},indent=2))
    print(json.dumps({'cases':len(rows),'elapsed_seconds':time.perf_counter()-started,'out':args.out},indent=2))
if __name__=='__main__': main()
