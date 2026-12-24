from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAM = ROOT/'third_party/attacc_simulator/ramulator2'


def build(directory):
    exe = directory/'ramulator_check'
    subprocess.run(['g++','-std=c++20','-O1','-DSPDLOG_COMPILED_LIB',
        *['-I'+str(RAM/x) for x in ('src','ext/yaml-cpp/include','ext/spdlog/include','ext/argparse/include')],
        str(HERE/'ramulator_check.cpp'),'-o',str(exe),'-L'+str(RAM),'-Wl,-rpath,'+str(RAM),'-lramulator'],check=True)
    return exe


def invoke(exe, trace=None):
    args = [exe,RAM/'attacc_bank.yaml']
    if trace is not None:
        args.append(trace)
    response = subprocess.check_output(args, text=True)
    timing = {}
    for line in response.splitlines():
        key,*value = line.split()
        if key=='org':
            timing[key] = list(map(int,value))
        elif key.startswith('n') or key in ('tCK_ps','accepted'):
            timing[key] = int(value[0])
    return timing
