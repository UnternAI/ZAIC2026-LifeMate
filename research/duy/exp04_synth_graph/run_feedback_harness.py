from __future__ import annotations
import argparse,json,socket,sys,time
from pathlib import Path

from feedback_harness.ledger import Ledger
from feedback_harness.services import GateServices,SavedTeacher
from feedback_harness.workflow import Controller
from api_pipeline.runtime import SyntheticRuntime
from api_pipeline.store import RunStore

def rpc(path,request):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)as s:
        s.settimeout(180);s.connect(path);s.sendall((json.dumps(request,ensure_ascii=False)+'\n').encode())
        with s.makefile('r')as f:return json.loads(f.readline())


if __name__=='__main__':main()
