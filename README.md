# 🚀 Multi-Provider Chat Engine with Context Management

## 📌 Overview

This project is a lightweight and extensible chat engine built using AutoGen AgentChat.  
It supports multiple Large Language Model (LLM) providers and automatically manages conversation context using token estimation and summarization.

The system provides a unified interface to interact with both local and cloud-based LLMs.

---

## ✨ Features

- Multi-provider support (Ollama, OpenRouter, vLLM)
- Automatic token counting
- Context window management
- Rolling conversation summaries
- Modular architecture
- Interactive command-line interface
- Easy model configuration

---

## 🏗️ Architecture

High-level flow:

User → CLI → Chat Engine → Provider → LLM  
             ↓  
        Token Counter  
             ↓  
        Chat Store

The engine dynamically selects models and providers and manages prompt size to avoid context overflow.

---

## 📂 Project Structure

.
├── main.py
├── engine_stub.py
├── chat_store.py
├── requirements.txt
├── engine/
│ ├── model_registry.py
│ ├── provider_factory.py
│ ├── tokenizer_factory.py
│ └── providers/
│ ├── ollama_provider.py
│ ├── openrouter_provider.py
│ └── vllm_provider.py


---

## 📁 File Description

### main.py
Entry point of the application.  
Provides CLI interface and handles user interaction.

### engine_stub.py
Core chat engine implementation.  
Handles:
- Prompt building
- Token checking
- Summarization
- LLM requests

### chat_store.py
Stores chat messages and conversation summaries in memory.

### model_registry.py
Defines available models, providers, tokenizers, and context limits.

### provider_factory.py
Creates provider clients dynamically based on model configuration.

### tokenizer_factory.py
Creates token counters for different tokenizer types.

### providers/
Contains provider implementations:
- Ollama (local models)
- OpenRouter (cloud API)
- vLLM (local inference server)

### requirements.txt
Lists all required Python dependencies.

---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name


🧠 Context Management

The system manages long conversations using:

Token estimation before each request

Soft context limit trigger (~95%)

Automatic summarization of old messages

Rolling memory replacement

Drift correction for better estimation

This prevents context overflow and maintains conversation continuity.

🎯 Purpose

This project is intended for:

Learning LLM system design

Multi-provider experimentation

AutoGen integration

Token management research

Building AI agent prototypes

Chat system development