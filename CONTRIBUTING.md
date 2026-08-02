# Contributing

## Setup
```bash
git clone https://github.com/<your-username>/Navigation-Agent.git
cd Navigation-Agent
pip install -r requirements.txt
```

## Branch naming
- `feat/your-feature` for new features
- `fix/your-fix` for bug fixes
- `docs/your-change` for documentation only

## Making changes
1. Fork the repo
2. Create a branch from `main`
3. Keep changes focused — one feature or fix per PR
4. Test that `python main.py` runs without errors before submitting

## Pull Request
- Describe what the change does and why
- If you change `config.py` defaults, explain the reasoning
- No `.pt` files, no `assets/` media in PRs (both gitignored)