from native import *
import platform,hashlib,sys
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def call(*args):return subprocess.run(args,capture_output=True,text=True).stdout.strip()
def info():
    a,r,l,v,w,u=map(lambda k:Path(os.environ[k]),'ARLVWU')
    env=dict(compiler=call('g++','--version').splitlines()[0],cmake=call('cmake','--version').splitlines()[0],
          python=sys.version,platform=platform.platform(),deps=call('python','-m','pip','freeze').splitlines())
    items=[]
    def add(name,path,lang,deps,cmd,verified,limit,base=None,archive=False):
        root=base or path
        def git(*args):return call('git','-C',str(root),*args)
        rev=git('rev-parse','HEAD')
        lic=next(root.glob('LICENSE*'),None)
        status=git('status','--porcelain') if not archive else 'git archive HEAD, pristine src'
        items.append(dict(project=name,path=str(path.resolve()),upstream=git('remote','get-url','origin') or 'local',commit=rev or 'unversioned',
            tag=git('tag','--points-at','HEAD') or 'none',branch=('archive' if archive else git('branch','--show-current') or 'detached/N/A'),
            status=status or ('clean' if rev else 'before/sys.sha256'),language=lang,dependencies=deps,
            license=lic.read_text(errors='ignore').splitlines()[0] if lic else 'unconfirmed',
            build=env['compiler']+' / '+env['cmake']+' / '+platform.python_version(),command=cmd,verified=verified,limits=limit))
    add('Ramulator2 original',r,'C++20','yaml-cpp 0.7 spdlog 1.11 argparse 2.9','original.sh + build.sh ddr + native.py','8 DDR4 tests','archive only, no PIM',archive=True)
    add('AttAcc',a,'Python','pandas numpy Ramulator','scripts/run_baselines.sh → original.sh','GPT-175B A100a','offline')
    add('AttAcc Ramulator',r,'C++20','CMake yaml-cpp spdlog argparse','./ramulator2 -f attacc_bank.yaml','PIM and HBM RD','HEAD + tracked and untracked patches')
    add('LLMSimulator',l,'C++','CMake + own Ramulator','build/run ../config.yaml (from build: ./run)','DeepSeekV3 decode','Qwen3 not verified')
    add('LLMSimulator Ramulator',l/'src/dram/ramulator2','C++','parent patch','use_ramulator off','inventory only','distinct ABI')
    for name,path in [('other CMU checkout',w),('CXL checkout',v)]:
        add(name,path,'C++','local build','not executed','inventory only','local changes')
    for name,path,cmd,scope in [('ATT',Path('att_dram'),'attention.py','ATT-06 simulation'),('EXP',Path('expert_die_sim'),'experts.py','G4 L32 logical'),('EXP core',Path('expert_sim'),'regression.py','original PU'),('bridge',Path('ramulator_bridge'),'exp_probe.sh','IDRAM')]:
        add(name,path,'Python + C++','torch, YAML, native libs',cmd,scope,'no physical sign-off',Path.cwd())
    add('SYS-EXP',X.parent/'simulator','Python','framework + adapters','regress.sh','Mock control','no E2E')
    hashes={str(p):sha(p) for p in [l/'build/run',l/'build/libllm_system.so',r/'ramulator2',r/'libramulator.so',r/'attacc_bank.yaml',
        Path('ramulator_bridge/libdie.so'),Path('configs/qwen3_30b_a3b.yaml'),u/'SYS-EXP-00_precheck_report.md',u/'router_trace_inventory.csv',u/'integration_readiness.json']}
    table('simulator_inventory.csv',items)
    dump('simulator_version_manifest.json',dict(components=items,environment=env,inputs=hashes))
    (D/'logs/ldd.log').write_text('\n'.join(str(p)+'\n'+call('ldd',p) for p in (r/'ramulator2',l/'build/run',Path('ramulator_bridge/libdie.so'))))
if __name__=='__main__':info()
