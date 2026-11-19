#!/usr/bin/env python3
"""Bounded local pause/exit controls; NOT AWS network-partition calibration.

Starts only test-created PD/TiKV/probe processes on reserved loopback ports.
Database files use an owned disk-backed temporary directory and are deleted only
after exact child processes are reaped. Source captures/config/logs are retained.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from powder.deploy import election_fleet as F
from powder.deploy.election_trial import http_json
from powder.deploy.election_timing import parse_captures


def reserve_ports(count):
    sockets=[]
    for _ in range(count):
        s=socket.socket();s.bind(('127.0.0.1',0));sockets.append(s)
    return sockets


def run(binary: Path, probe: Path, *, hibernate=True, fault='pause', hold_s=12, out_root=None):
    if fault not in ('pause','exit') or not 1 <= hold_s <= 15:
        raise ValueError('unsupported bounded local control')
    out_root=Path(out_root or ROOT/'outputs/tidb/election-discrepancy-trace/local')
    out_root.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix=f'{fault}-h{int(hibernate)}-',dir=out_root))
    data_parent=Path.home()/'.cache/powder/election-local-data';data_parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(data_parent).free<8*1024**3:raise RuntimeError('local test data needs disk space')
    data=tempfile.TemporaryDirectory(prefix='owned-',dir=data_parent)
    trace=Path(tempfile.mkdtemp(prefix='powder-local-trace-',dir='/dev/shm'))
    ports=reserve_ports(9);procs=[];logs=[];writer_stop=threading.Event();writer=None
    def port(i):return ports[i].getsockname()[1]
    pdport,peerport=port(0),port(1);kvports=[port(i) for i in (2,3,4)];statusports=[port(i) for i in (5,6,7)];gwport=port(8)
    pd=f'http://127.0.0.1:{pdport}';gateway=f'http://127.0.0.1:{gwport}'
    def start(program,args,name,indices,env=None):
        for i in indices:ports[i].close()
        log=(out/(name+'.stdout')).open('w');logs.append(log)
        p=subprocess.Popen([str(program),*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        procs.append(p);return p
    def get(path):
        import urllib.request
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(pd+path,timeout=2) as response:return json.load(response)
    def captures():
        return [e for file in trace.glob('leader-*.csv') for e in parse_captures(file.read_text())]
    result={'kind':'local_control_not_AWS_partition_calibration','status':'setup','hibernate':hibernate,'fault':fault,'hold_s':hold_s,
            'nominal_timeout_s':1,'directory':str(out),'trace_directory':str(trace),'data_directory':data.name}
    try:
        pcfg=out/'pd.toml';pcfg.write_text(F.pd_config(3))
        cache=Path.home()/'.cache/powder/tidb/v8.5.8/pd-v8.5.8/pd-server'
        start(cache,['--name','pd','--data-dir',str(Path(data.name)/'pd'),'--client-urls',pd,'--advertise-client-urls',pd,
              '--peer-urls',f'http://127.0.0.1:{peerport}','--advertise-peer-urls',f'http://127.0.0.1:{peerport}',
              '--initial-cluster',f'pd=http://127.0.0.1:{peerport}','--config',str(pcfg),'--log-file',str(out/'pd.log')],'pd',(0,1))
        until=time.monotonic()+30
        while True:
            try:
                if get('/health'):break
            except Exception:
                if time.monotonic()>until:raise
            time.sleep(.1)
        env=dict(os.environ,POWDER_ELECTION_TRACE_DIR=str(trace))
        voters=[]
        for i,(kp,sp) in enumerate(zip(kvports,statusports)):
            cfg=out/f'tikv-{i}.toml'
            text=F.tikv_config(F.REGIONS[i],f'synthetic-local-az{i}',f'rf3-v{i+1}')
            text+='\nhibernate-regions='+str(hibernate).lower()+'\n[storage.block-cache]\ncapacity="128MB"\n'
            cfg.write_text('memory-usage-limit="1GB"\n'+text)
            voters.append(start(binary,['--addr',f'127.0.0.1:{kp}','--advertise-addr',f'127.0.0.1:{kp}',
                '--status-addr',f'127.0.0.1:{sp}','--pd',f'127.0.0.1:{pdport}','--data-dir',str(Path(data.name)/f'kv{i}'),
                '--config',str(cfg),'--log-file',str(out/f'tikv-{i}.log')],f'tikv-{i}',(i+2,i+5),env))
        until=time.monotonic()+90
        while True:
            if any(p.poll() is not None for p in procs):raise RuntimeError('local service exited before health')
            try:
                doc=get('/pd/api/v1/regions')
            except Exception:
                if time.monotonic()>until:raise
                time.sleep(.2)
                continue
            if doc.get('regions') and all(len(r.get('peers',[]))==3 and r.get('leader') and not r.get('pending_peers')
                    and not r.get('down_peers') and all(p.get('role_name')=='Voter' for p in r['peers']) for r in doc['regions']):break
            if time.monotonic()>until:raise RuntimeError('local voters did not settle')
            time.sleep(.2)
        start(probe,['serve','--listen',f'127.0.0.1:{gwport}','--allow-addr',','.join(f'127.0.0.1:{p}' for p in kvports)],'gateway',(8,))
        until=time.monotonic()+10
        while True:
            try:
                if http_json('GET',gateway+'/health')['ok']:break
            except Exception:
                if time.monotonic()>until:raise
            time.sleep(.1)
        stores={x['store']['id']:x['store']['address'] for x in get('/pd/api/v1/stores')['stores']}
        body=None
        for region in doc['regions']:
            leader,epoch=region['leader'],region['epoch']
            b={'addr':stores[leader['store_id']],'region_id':region['id'],'conf_ver':epoch['conf_ver'],'version':epoch['version'],
               'peer_id':leader['id'],'store_id':leader['store_id'],'key':'calibration-check','value':'warm','timeout_ms':200}
            if http_json('POST',gateway+'/write',body=b)['ok']:body=b;break
        if body is None:raise RuntimeError('no Region accepted the raw key')
        def workload():
            while not writer_stop.is_set():
                try:http_json('POST',gateway+'/write',body=body,timeout=.5)
                except Exception:pass
                writer_stop.wait(.1)
        writer=threading.Thread(target=workload,daemon=True);writer.start();time.sleep(3)
        oldpeer=body['peer_id'];oldterm=max(e.term for e in captures() if e.peer_id==oldpeer)
        oldindex=kvports.index(int(body['addr'].rsplit(':',1)[1]));oldproc=voters[oldindex]
        before=time.time_ns();os.kill(oldproc.pid,signal.SIGSTOP if fault=='pause' else signal.SIGKILL)
        if fault=='exit':oldproc.wait(timeout=2)
        else:
            until=time.monotonic()+1
            while Path(f'/proc/{oldproc.pid}/stat').read_text().rsplit(')',1)[1].split()[0] not in ('T','t'):
                if time.monotonic()>until:raise RuntimeError('leader did not pause')
                time.sleep(.001)
        after=time.time_ns();until=time.monotonic()+hold_s;event=None
        target={p['id'] for p in region['peers']}-{oldpeer}
        while time.monotonic()<until:
            found=[e for e in captures() if e.peer_id in target and e.term>oldterm and e.wall_ns>=before]
            if found:event=min(found,key=lambda e:e.wall_ns);break
            time.sleep(.01)
        result.update(status='completed_control',region_id=region['id'],old_peer=oldpeer,old_term=oldterm,fault_before_ns=before,fault_after_ns=after,
                      source_event=event.as_dict() if event else None,recovered=event is not None,
                      duration_s=(event.wall_ns-(before+(after-before)//2))/1e9 if event else None)
    except BaseException as error:
        result.update(status='failed_setup_or_control',error_type=type(error).__name__)
        raise
    finally:
        writer_stop.set()
        for p in procs:
            if p.poll() is None:
                try:os.kill(p.pid,signal.SIGCONT)
                except ProcessLookupError:pass
                p.terminate()
        for p in procs:
            try:p.wait(timeout=6)
            except subprocess.TimeoutExpired:p.kill();p.wait(timeout=3)
        if writer:writer.join(timeout=1)
        for f in logs:f.close()
        for s in ports:s.close()
        for file in trace.glob('leader-*.csv'):shutil.copyfile(file,out/file.name)
        data.cleanup()
        result['exact_test_processes_reaped']=True;result['owned_database_data_removed']=True
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result


def main(argv=None):
    def interrupted(*_args):
        raise KeyboardInterrupt('diagnostic terminated; reaping exact test children')
    signal.signal(signal.SIGTERM, interrupted)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--binary',type=Path,required=True);ap.add_argument('--probe',type=Path,required=True)
    ap.add_argument('--hibernate',choices=('on','off'),default='on');ap.add_argument('--fault',choices=('pause','exit'),default='pause')
    ap.add_argument('--hold-s',type=float,default=12);a=ap.parse_args(argv)
    run(a.binary.resolve(),a.probe.resolve(),hibernate=a.hibernate=='on',fault=a.fault,hold_s=a.hold_s)


if __name__=='__main__':main()
