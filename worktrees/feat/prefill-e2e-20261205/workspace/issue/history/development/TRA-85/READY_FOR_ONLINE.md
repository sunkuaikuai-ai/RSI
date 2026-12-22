# TRA-85 online gate

**NO-GO for RSI.** The `_request_pages` overlay is withdrawn from the queue. Its two prior 64K CPU runs saved 0.312–0.328 ms in page planning. [Prior CPU result](offline-check.json) · [Prior CPU recheck](offline-recheck.json) · [Withdrawn manifest](page-plan-historical.json)

The eight-rank nmz30 audit gives **8.166–9.879 ms** of idle overlap for the union of request admission, block-table staging, Core inputs and PCP preparation on 32K steps. It gives **6.197–6.246 ms** on the 6,656-token step. The retained TRA-80 source preserves the measured methods. The available trace captures 64K warm, and 4K has request-contract evidence only. The evidence supports leaving TRA-85 out of the online queue. [Eight-rank summary](step-start-summary.log) · [Source check](retained-source-and-contract.log) · [Trace evidence](evidence.md)
