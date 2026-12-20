from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id = "Mascinissa/LOOPerSet",
    filename = "data/pact25/looperset_v3_pact_validation_compact.jsonl.gz",
    repo_type = "dataset",
    local_dir = ".",
)

print("Dataset has been downloaded on the path: ", path)