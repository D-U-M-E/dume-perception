import rclpy,types
from .logging import L
class Pub:
    def __init__(s,t): s.t=t;s.n=0
    def publish(s,m):
        if not rclpy.ok(): raise rclpy.RCLError("Failed to publish: publisher's context is invalid")
        s.n+=1
        if s.n==20: open("/tmp/pub.txt","a").write(s.t+" "+str(m.data)[:150]+"\n")
    def get_subscription_count(s): return 0
class Node:
    def __init__(s,n): s.l=L(n)
    def get_logger(s): return s.l
    def create_publisher(s,k,t,q): return Pub(t)
    def create_timer(s,e,f): rclpy.T.append(f)
    def get_clock(s): return types.SimpleNamespace(now=lambda:types.SimpleNamespace(to_msg=lambda:types.SimpleNamespace(sec=1798585167,nanosec=0)))
