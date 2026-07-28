# Hybrid Voice Command Receiver

A small standalone first deployment version:

```text
Browser microphone
    -> POST audio to the Linux server
    -> faster-whisper ASR
    -> deterministic command matching
    -> action + target result
```

TCP sending is intentionally not included yet.

## Folder structure

```text
hybrid_voice_receiver/
├── environment.yml
├── requirements.txt
├── server.py
├── asr_engine.py
├── matcher.py
├── command_definitions.py
├── start_server.sh
├── static/
│   ├── index.html
│   ├── start_web.bat
│   └── start_web.ps1
├── tests/
│   └── test_matcher.py
├── recordings/
└── logs/
```

## 1. Create the Conda environment

This project uses its own independent Conda environment.

The project can be placed in any directory. No absolute path, username, server IP, or existing Conda environment is required.

Enter the project directory:

```bash
cd hybrid_voice_receiver
```

Create the environment from `environment.yml`:

```bash
conda env create -f environment.yml
```

Activate the environment:

```bash
conda activate hybrid_voice_receiver
```

Verify the environment:

```bash
python --version
python -m pip check
```

If `environment.yml` has been changed, update the existing environment with:

```bash
conda activate hybrid_voice_receiver
conda env update -f environment.yml --prune
```

To completely recreate the environment:

```bash
conda deactivate
conda env remove -n hybrid_voice_receiver
conda env create -f environment.yml
conda activate hybrid_voice_receiver
```
## Windows

You can just click start_server.bat to start now.

## linux

run 

```bash
./start_server.sh
```

## Download Test Dataset



```bash
python -m pip install kaggle
```
