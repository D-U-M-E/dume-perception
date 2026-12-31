import enum
class LoggingSeverity(enum.IntEnum): DEBUG=10;INFO=20;WARN=30;ERROR=40
class L:
    lv=20
    def __init__(s,n): s.n=n
    def set_level(s,l): s.lv=int(LoggingSeverity(l))
    def p(s,l,k,t):
        if l>=s.lv: print(f"[{k}] [{s.n}]: {t}",flush=True)
    def info(s,t): s.p(20,"INFO",t)
    def warning(s,t): s.p(30,"WARN",t)
    def error(s,t): s.p(40,"ERROR",t)
