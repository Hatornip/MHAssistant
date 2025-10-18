# 🧠 MHAssistant: Frugal & Local Mental Health Assistant

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Unsloth](https://img.shields.io/badge/Unsloth-Optimized-green)
![License](https://img.shields.io/badge/License-Apache_2.0-orange)
![Status](https://img.shields.io/badge/Status-Proof_of_Concept-yellow)

## 📋 Contexte du Projet
L'objectif est de démontrer la faisabilité technique d'un **LLM spécialisé en santé mentale**, capable de tourner sur du matériel grand public (**Frugalité**) tout en garantissant qu'aucune donnée ne quitte la machine (**Confidentialité/RGPD**).

## 🎯 Objectifs Techniques
*   **Fine-Tuning Frugal :** Adaptation de `Llama-3-8B` sur un GPU grand public (8GB VRAM) grâce à la quantification 4-bit et QLoRA.
*   **Alignement Thérapeutique :** Le modèle passe d'un assistant générique à un conseiller empathique utilisant des techniques d'écoute active.
*   **Inférence Locale :** Aucune API externe (type OpenAI) n'est utilisée, garantissant une confidentialité totale des échanges.

## 🛠️ Architecture & Technologies

*   **Modèle de base :** `Meta-Llama-3-8B-Instruct`
*   **Optimisation :** [Unsloth](https://github.com/unslothai/unsloth) (Accélération du fine-tuning x2, réduction VRAM -60%)
*   **Technique :** QLoRA (Quantized Low-Rank Adaptation) en 4-bit.
*   **Données :** `Amod/mental_health_counseling_conversations` (Filtré pour optimiser la longueur de contexte).

## 🚀 Installation

Ce projet est optimisé pour tourner sous **WSL2 (Windows Subsystem for Linux)** ou Linux natif avec un GPU NVIDIA (min 6GB VRAM).

1. **Cloner le repo**
   ```bash
   git clone https://github.com/Hatornip/MHAssistant.git
   cd MHAssistant
2. **Créer l'environnement virtuel**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
3. **Installer les dépendances**
   ```bash
   pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu130

   pip install unsloth
## 💻 Utilisation
1. Entraînement (Fine-Tuning)
Le script src/train.py télécharge le modèle, applique le filtrage des données pour éviter les dépassements de mémoire, et lance l'entraînement.
   ```bash
   python src/train.py
2. Discussion (Inférence)
Pour tester le modèle fine-tuné en mode conversationnel :
   ```bash
   python src/chat.py
