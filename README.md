# Endemic Markov Factorization, Sharp Thompson Contraction, Volterra-KL Lyapunov Laws, and Green-Kubo Perron-Centrality Control for Multigroup SIS Epidemic Networks

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden)  
**AIRR Record:** `ARR-2026-352ESGYHXQ9Y0VDJ` (`v1.0.0`)  
**AIRR Page:** https://airr.science/papers/ARR-2026-352ESGYHXQ9Y0VDJ/

## Quick Reproduction

```bash
python scripts/verify_all.py
pytest -q
python scripts/generate_figures.py
```

All four theorems are verified across 270 randomized network instances with zero bound violations (`4/4` unit tests passing in `tests/test_sis_network.py`).
