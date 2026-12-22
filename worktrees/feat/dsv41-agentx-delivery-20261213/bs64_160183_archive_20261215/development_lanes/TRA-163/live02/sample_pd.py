import json
import re
import sys
import time
import urllib.request
from pathlib import Path

path=Path(sys.argv[1])
duration=int(sys.argv[2])
end=time.monotonic()+duration+180
pattern=re.compile(r'^vllm:([a-z0-9_]+)\{.*?engine="([0-9]+)"')
fields=set("num_requests_running num_requests_waiting num_preemptions_total prefix_cache_queries_total prefix_cache_hits_total request_queue_time_seconds_count request_queue_time_seconds_sum request_prefill_time_seconds_sum prompt_tokens_total generation_tokens_total kv_cache_usage_perc spec_decode_num_accepted_tokens_total spec_decode_num_draft_tokens_total".split())
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
while time.monotonic()<end and not (path/'driver.status').exists():
    result = {"time":time.time()}
    for role,endpoint in (("P","1.1.1.5:1659"),("D","127.0.0.1:8020")):
        try:
            with opener.open("http://"+endpoint+"/metrics",timeout=4) as response:
                payload=response.read().decode()
            counters={}
            for line in payload.splitlines():
                match=pattern.match(line)
                if match and match[1] in fields:
                    counters.setdefault(match[2],{})[match[1]]=float(line.split()[-1])
            result[role]=counters
        except (OSError,ValueError) as error:
            result[role+"_error"]=str(error)[:140]
    print(json.dumps(result,separators=(",",":")),flush=True)
    time.sleep(2)
