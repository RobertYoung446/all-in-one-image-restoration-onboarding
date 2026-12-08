# Local Codex → GitHub → ModelScope Workflow

## Daily local development

1. Activate the environment: `conda activate ir-basics`.
2. Pull the latest reviewed code before starting new work.
3. Make one focused change and run a small local verification.
4. Inspect `git status` and `git diff`; never stage datasets, weights, credentials, internal materials, or large logs.
5. Commit only a meaningful, verified unit of work.

## Before a formal cloud experiment

1. Run a local smoke test with a small input.
2. Create an experiment ID and a dedicated configuration.
3. Commit the exact code and configuration, then push them to GitHub.
4. Record the Git commit in the experiment metadata.

## On ModelScope GPU

1. Clone or pull the repository and verify the current Git commit.
2. Record Python, PyTorch, CUDA, and GPU information.
3. Verify all data, checkpoint, and output paths with a small run.
4. Run the experiment and save metadata, CSV summaries, concise logs, and representative figures.
5. Persist or download important checkpoints immediately; never leave the only copy on a temporary instance.

## Returning results to GitHub

1. Copy back lightweight CSV/JSON records, reports, and selected figures.
2. Keep datasets, large checkpoints, and bulk runtime logs outside ordinary Git.
3. Update the experiment record and README using only observed results.
4. Commit the result summary with the corresponding experiment ID.
