"""Paired Tier-0 runner used by research.auto in a configured CUDA environment.

Usage: python -m research.tasklets_runner INPUT_JSON OUTPUT_JSON
Runs one fixed LR per task/seed; no adaptive test-set evaluation or LR sweep.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .contract import TASKS


def run(argv, cwd, log, env):
    with open(log,'ab',buffering=0) as f:
        subprocess.run(argv,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def main(input_path, output_path):
    inp=json.loads(Path(input_path).read_text()); settings=inp['runner_settings']
    python=settings['python']; datasets=settings['datasets']; tokenizer=settings['tokenizer']
    train_args=settings['training_args']; config=inp['config_path']; base=inp['control_commit']
    if settings.get('sorting_cache_verified') is not True: raise ValueError('sorting cache parity must be verified before running')
    if not Path(python).is_absolute(): raise ValueError('runner python must be absolute')
    if set(datasets) != set(TASKS): raise ValueError('datasets must cover exactly Tier 0')
    if not isinstance(train_args,list) or not all(isinstance(x,str) for x in train_args): raise ValueError('training_args must be a string array')
    reserved=('--job.config_file','--job.dump_folder','--model.config','--model.tokenizer_path',
              '--training.data_backend','--training.dataset','--training.dataset_split',
              '--training.validation_dataset_split','--training.validation_dataset',
              '--training.seed','--checkpoint.load_step','--checkpoint.disable_checkpoint')
    if any(x.split('=',1)[0] in reserved for x in train_args): raise ValueError('training_args override a controlled option')
    root=Path(output_path).resolve().parent; candidate=Path(inp['candidate_dir']).resolve(); src=Path(inp['control_repo']).resolve()
    control=root/'control'
    if not control.exists():
        subprocess.run(['git','clone','--no-hardlinks','--no-checkout',str(src),str(control)],check=True)
        subprocess.run(['git','checkout','--detach',base],cwd=control,check=True)
    def sha(path): return subprocess.check_output(['git','rev-parse','HEAD'],cwd=path,text=True).strip()
    if sha(candidate)!=inp['candidate_commit'] or sha(control)!=base: raise ValueError('checkout commit mismatch')
    env=os.environ.copy(); env['WANDB_MODE']='disabled'; env['TOKENIZERS_PARALLELISM']='false'
    # The same installed environment and fixed recipe apply to both arms.
    # The shim must be installed before anything builds a model: fla.layers.attn raises at
    # construction time, so without it this inspection fails and every job dies here.
    # tools/with_sdpa.py documents the same requirement for conversion and evaluation.
    inspector='''import json,sys\nimport tools.sdpa_attn_compat as _compat\n_compat.install()\nimport fla,custom_models\nfrom transformers import AutoConfig,AutoModelForCausalLM\nc=AutoConfig.from_pretrained(sys.argv[1]); m=AutoModelForCausalLM.from_config(c); print(json.dumps({"layers":c.num_hidden_layers,"parameters":sum(p.numel() for p in m.parameters())}))'''
    inspected=subprocess.run([python,'-c',inspector,str(candidate/config)],cwd=candidate,env=env,text=True,capture_output=True,check=True)
    info=json.loads(inspected.stdout.splitlines()[-1])
    checked_control=subprocess.run([python,'-c',inspector,str(control/config)],cwd=control,env=env,text=True,capture_output=True,check=True)
    control_info=json.loads(checked_control.stdout.splitlines()[-1])
    if info['layers']!=2 or info['parameters']>inp['max_parameters']: raise ValueError('candidate violates architecture constraints')
    if control_info['layers']!=2 or abs(info['parameters']-control_info['parameters'])>inp['max_param_delta']: raise ValueError('control is not depth- and parameter-matched')
    scores={arm:{} for arm in ('candidate','control')}
    for arm,code in (('candidate',candidate),('control',control)):
        for task in TASKS:
            scores[arm][task]={}
            for seed in inp['seeds']:
                case=root/'runs'/arm/task/str(seed); case.mkdir(parents=True,exist_ok=True)
                marker=case/'complete.json'
                if marker.exists():
                    row=json.loads(marker.read_text())
                else:
                    dump=case/'train'; results=case/'eval.csv'
                    manifest={'arm':arm,'task':task,'seed':seed,'commit':sha(code),'dataset':datasets[task],
                              'split':inp['splits'],'config':config,'recipe':train_args,'tokenizer':tokenizer}
                    manifest_path=case/'manifest.json'
                    if manifest_path.exists():
                        if json.loads(manifest_path.read_text()) != manifest: raise ValueError('run manifest mismatch')
                    else:
                        if dump.exists() or results.exists(): raise ValueError('partial run without manifest')
                        tmp=manifest_path.with_suffix('.tmp'); tmp.write_text(json.dumps(manifest,sort_keys=True)); os.replace(tmp,manifest_path)
                    if dump.exists() and not results.exists():
                        checkpoints=list((dump/'checkpoint').glob('step-*'))
                        def number(path):
                            try: return int(path.name.split('-')[-1])
                            except ValueError: return -1
                        checkpoints=sorted((x for x in checkpoints if number(x)>=0),key=number)
                        if not checkpoints: raise ValueError(f'no checkpoint for {case}; reconcile manually')
                        latest=checkpoints[-1]
                        # Ask PyTorch to decode metadata and verify all referenced shard files.
                        verify='''import sys
from pathlib import Path
from torch.distributed.checkpoint import FileSystemReader
p=Path(sys.argv[1]); m=FileSystemReader(p).read_metadata()
paths={str(v.relative_path) for v in m.storage_data.values()}
assert paths and all((p/x).is_file() and (p/x).stat().st_size>0 for x in paths)'''
                        subprocess.run([python,'-c',verify,str(latest)],cwd=code,env=env,check=True)
                    if results.exists():
                        with results.open(newline='') as f: rows=list(csv.DictReader(f))
                        if len(rows)!=1 or rows[0]['task'].replace('_','-')!=task or rows[0]['split']!=inp['splits']['validation']:
                            raise ValueError('partial result is invalid; reconcile manually')
                        row={'score':float(rows[0]['primary_accuracy']),'task':task,'seed':seed,'commit':sha(code),'split':inp['splits']['validation']}
                        temp=marker.with_suffix('.tmp'); temp.write_text(json.dumps(row)); os.replace(temp,marker)
                        scores[arm][task][str(seed)]=row['score']
                        continue
                    job_cfg=src/'configs'/'fla_tb.toml'
                    train=[python,'-m','torch.distributed.run','--standalone','--nproc_per_node=1','-m','tools.train_sdpa',
                      '--job.config_file',str(job_cfg),'--job.dump_folder',str(dump),
                      '--model.config',str(code/config),'--model.tokenizer_path',tokenizer,
                      '--training.data_backend','tasklets','--training.dataset',datasets[task],
                      '--training.dataset_split',inp['splits']['train'],
                      '--training.validation_dataset_split',inp['splits']['validation'],
                      '--training.seed',str(seed),'--checkpoint.enable_checkpoint','--checkpoint.load_step','-1',*train_args]
                    run(train,code,case/'train.log',env)
                    run([python,'-m','tools.with_sdpa','flame.utils.convert_dcp_to_hf','--path',str(dump),'--step','-1','--config',str(code/config),'--tokenizer',tokenizer],code,case/'convert.log',env)
                    run([python,'-m','tools.with_sdpa','tasklets.evaluate','--model-name',str(dump),'--task',task.replace('-','_'),'--dataset-name',datasets[task],'--split',inp['splits']['validation'],'--device','cuda','--dtype',settings.get('dtype','bfloat16'),'--results-csv',str(results)],code,case/'eval.log',env)
                    with results.open(newline='') as f: rows=list(csv.DictReader(f))
                    if len(rows)!=1 or rows[0]['task'].replace('_','-')!=task or rows[0]['split']!=inp['splits']['validation']:
                        raise ValueError(f'invalid result {results}')
                    row={'score':float(rows[0]['primary_accuracy']),'task':task,'seed':seed,'commit':sha(code),'split':inp['splits']['validation']}
                    temp=marker.with_suffix('.tmp'); temp.write_text(json.dumps(row)); os.replace(temp,marker)
                if row['task']!=task or row['seed']!=seed or row['commit']!=sha(code) or row['split']!=inp['splits']['validation']:
                    raise ValueError('completed run provenance mismatch')
                scores[arm][task][str(seed)]=row['score']
    result={'split':inp['splits']['validation'],'candidate_commit':inp['candidate_commit'],'control_commit':base,'num_layers':info['layers'],'parameter_count':info['parameters'],'control_num_layers':control_info['layers'],'control_parameter_count':control_info['parameters'],'scores':scores}
    out=Path(output_path); temp=out.with_suffix('.tmp'); temp.write_text(json.dumps(result)); os.replace(temp,out)


if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit(__doc__)
    main(sys.argv[1],sys.argv[2])
