# Open Technical & Operational Questions

1. **Official Managed API Availability:** When will BharatGen's waitlist-only Patram 1.5 hosted API become generally available, and what are its SLA, rate limits, and data residency terms?
2. **Exact VRAM Peak Under Multi-Page Invoices:** Benchmark peak GPU memory for `bharatgenai/Patram1.5-7B` when sending 3–5 rendered 200-DPI invoice pages in a single chat-completions prompt vs. page-by-page extraction with merge.
3. **4-Bit Quantization Impact on Abstention:** Does NF4 4-bit quantization degrade Patram 1.5's ability to output calibrated `"ABSTAIN"` tokens or accurately transcribe subtle GSTIN characters (`0`/`O`, `1`/`I`, `8`/`B`)?
4. **Devanagari / Regional Script Glyph Accuracy:** Expand the synthetic generator with bundled Noto Sans Devanagari / Tamil fonts and evaluate mixed-script invoice line-item accuracy on real GPU inference.
5. **Discount, Reverse-Charge, Cess & TCS Extensions:** Current rules R1–R13 cover core CGST/SGST/IGST math. Production Indian ERP deployments should add configurable trade-discount, round-off (±₹1), TDS, GST Cess, and Reverse Charge Mechanism (RCM) checks.
6. **Three-Way Matching (PO + GRN + Invoice):** Extend the PO matching engine to optionally incorporate Goods Receipt Notes (GRN) so partial deliveries billed in multiple invoices are tracked accurately.
7. **Enterprise Authentication & RBAC:** The current API provides optional `X-API-Key` header protection and reviewer attribution strings. Production rollouts should integrate OIDC/SSO and role-based access control.
8. **vLLM Patch Compatibility:** Verify whether the upstream `vllm_patch/launch_vllm.sh` distributed inside `bharatgenai/Patram1.5-7B` is required for the latest `vllm` release on the target GPU host.
