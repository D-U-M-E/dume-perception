import signal,os,time
_ok=True; T=[]
def ok(): return _ok
class RCLError(RuntimeError): pass
from . import logging,executors,node
def _int(*a):
    global _ok; _ok=False
def init(): signal.signal(signal.SIGINT,_int)
def spin(n):
    end=time.time()+float(os.environ.get("SECS","9"))
    while time.time()<end:
        for f in T: f()
        time.sleep(.05)
    # ctrl+c in the middle of a look: context goes invalid, then publish throws
    n.extras and n.extras.worker and n.extras.worker.terminate()
    if os.environ.get("REAL"): raise RuntimeError("a real bug")
    _int(); T[0](); raise executors.ExternalShutdownException()
