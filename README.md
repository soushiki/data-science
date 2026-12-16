# Data Science Portfolio

End-to-end data science projects built on real, messy public data. Each one goes from raw data to cleaning, modeling, honest evaluation and an interactive dashboard.

🔗 **[Browse the dashboards](https://soushiki.github.io/data-science/)** · 📄 **[CV](https://soushiki.github.io/data-science/cv/)** ([PDF EN](docs/cv/cv-en.pdf) · [PDF ES](docs/cv/cv-es.pdf))

## Projects

| Project | Question | Data | Methods | Links |
|---|---|---|---|---|
| [**NYC 311 Delays**](projects/nyc-311-delays) | Which city service requests will be resolved slower than comparable requests? | NYC Open Data API, ~400k requests (2026) | Leakage-safe features, out-of-time validation, gradient boosting, lift analysis | [Dashboard](https://soushiki.github.io/data-science/nyc-311-delays/) · [Write-up](projects/nyc-311-delays/README.md) |
| [**GB Electricity Demand**](projects/gb-electricity-demand) | Can a weather-driven model beat Great Britain's grid operator at forecasting tomorrow's demand? | NESO demand + forecast archive, Open-Meteo historical forecasts (2022–2026) | Time-series features, gradient boosting, conformal prediction intervals, benchmark vs. official forecasts | [Dashboard](https://soushiki.github.io/data-science/gb-electricity-demand/) · [Write-up](projects/gb-electricity-demand/README.md) |
| [**Email Uplift**](projects/email-uplift) | Who should get the email? A/B test readout and targeting decision | 64k-customer randomized experiment (MineThatData) | SRM and balance checks, bootstrap CIs, Holm, CUPED-style adjustment, power, S/T/X uplift learners, offline policy evaluation | [Dashboard](https://soushiki.github.io/data-science/email-uplift/) · [Write-up](projects/email-uplift/README.md) |
| [**Colombia Theft Data Quality**](projects/colombia-theft-quality) | How much of Colombia's police theft data can you use as-is? (55.7% usable as-is) | datos.gov.co, 3 Policía Nacional theft datasets, 1.35M rows (2010–2026) | pandera validation, SQLAlchemy (SQLite / Postgres CI), reject + flag rules, series break checks | [Dashboard](https://soushiki.github.io/data-science/colombia-theft-quality/) · [Write-up](projects/colombia-theft-quality/README.md) |

## Repository layout

```
projects/<name>/     self-contained project: src/, README, figures, requirements.txt, run_all.py
docs/                GitHub Pages site: landing page + one dashboard per project
```

Every project is reproducible on its own:

```bash
cd projects/<name>
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
python run_all.py
```
