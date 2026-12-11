# Team workflow

Each member works from their own GitHub account so that every contribution is visible.

## 1. Use your own identity

```bash
git config --global user.name "First Last"
git config --global user.email "your-github-email"
```

Never push someone else's code on their behalf.

## 2. One branch per member

```bash
git checkout -b m2-env          # m1-data, m2-env, m3-agent, m4-eval
git add env.py
git commit -m "env: termination criterion C"
git push -u origin m2-env
```

Then open a **pull request** to `main`; another member reviews and merges it.

## 3. Small, regular commits

Format: `<module>: <what was done>` — e.g. `agent: moving-average baseline`, `data: create splits`.

## 4. Before every pull request

```bash
python -m pytest -q
python run.py --config configs/dummy.yaml
```

Both must pass. If the interface contract (see README) has to change, tell the team first.

## 5. Do not commit

Dataset, weights (`*.pt`), cache (`*.npz`), raw logs and results — they are in `.gitignore`.
