#!/usr/bin/env python3
"""Run repeatable real-time live sessions and export JSON plus Markdown."""
import argparse, json, statistics, time, urllib.parse, urllib.request
from pathlib import Path

def post(url, data):
    body=urllib.parse.urlencode(data).encode()
    with urllib.request.urlopen(urllib.request.Request(url,data=body),timeout=60) as r:return json.load(r)
def get(url):
    with urllib.request.urlopen(url,timeout=30) as r:return json.load(r)
def pct(v,p):
    v=sorted(v); return v[min(len(v)-1,round((len(v)-1)*p))] if v else None
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--api',default='http://127.0.0.1:8080');p.add_argument('--seconds',type=int,default=120);p.add_argument('--quality',type=int,default=2);p.add_argument('--window',type=float,default=4);p.add_argument('--tokens',type=int,default=64);p.add_argument('--output',type=Path,default=Path('live-benchmark.json'));a=p.parse_args()
s=post(a.api+'/v1/live/sessions',{'source':a.source,'prompt':'Describe the current scene briefly.','mode':'interval','interval_seconds':a.window,'min_gap_seconds':0,'window_seconds':a.window,'sensitivity':.5,'quality':a.quality,'max_tokens':a.tokens,'rtsp_transport':'tcp','drop_stale':'true','max_pending_segments':1})
deadline=time.time()+a.seconds
while time.time()<deadline and s['status'] not in ('error','stopped'):
    time.sleep(2);s=get(a.api+'/v1/live/sessions/'+s['id'])
post(a.api+'/v1/live/sessions/'+s['id']+'/stop',{})
for _ in range(30):
    time.sleep(1);s=get(a.api+'/v1/live/sessions/'+s['id'])
    if s['status'] in ('stopped','error'):break
r=s['results']; valid=[x for x in r if x.get('source_duration_seconds',0)>=a.window*.9];delays=[x['live_delay_seconds'] for x in valid];rtfs=[x['segment_rtf'] for x in valid];trend=(delays[-1]-delays[0]) if len(delays)>1 else 0
last=valid[-1] if valid else {};report={'source':a.source,'duration_seconds':a.seconds,'source_width':last.get('source_width'),'source_height':last.get('source_height'),'source_fps':last.get('source_fps'),'quality':a.quality,'window_seconds':a.window,'samples':len(valid),'discarded_partial_windows':len(r)-len(valid),'delay_p50_seconds':pct(delays,.5),'delay_p95_seconds':pct(delays,.95),'delay_growth_seconds':trend,'rtf_p50':pct(rtfs,.5),'rtf_p95':pct(rtfs,.95),'dropped_segments':s['telemetry']['dropped_segments'],'stable':bool(rtfs) and pct(rtfs,.95)<.8 and trend<a.window*.5 and not s['telemetry']['dropped_segments'],'raw_session':s}
a.output.write_text(json.dumps(report,indent=2));md=a.output.with_suffix('.md');md.write_text('| Quality | Window | Samples | Delay p50 | Delay p95 | RTF p95 | Dropped | Stable |\n|---:|---:|---:|---:|---:|---:|---:|:---:|\n'+f"| {a.quality} | {a.window:.1f}s | {len(r)} | {report['delay_p50_seconds']:.2f}s | {report['delay_p95_seconds']:.2f}s | {report['rtf_p95']:.2f} | {report['dropped_segments']} | {'yes' if report['stable'] else 'no'} |\n")
print(json.dumps({k:v for k,v in report.items() if k!='raw_session'},indent=2));print(md)
