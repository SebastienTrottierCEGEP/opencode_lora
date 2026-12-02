# Lanceur local OpenCode + LFM3

`run-opencode.sh` télécharge le modèle LFM3-1.7B Q4_K_M et son adaptateur LoRA OpenCode depuis Hugging Face, construit une image Docker contenant `llama-server` compilé avec CUDA NVIDIA, démarre le serveur, puis lance OpenCode dans ce projet. Le conteneur est arrêté à la fermeture d’OpenCode.

## Prérequis

- Linux, un GPU NVIDIA et un pilote NVIDIA fonctionnel
- OpenCode accessible avec la commande `opencode`
- Docker avec un daemon accessible et le NVIDIA Container Toolkit (`--gpus all`)
- `curl` et `sha256sum`
- Accès réseau à GitHub et Hugging Face

La compilation se fait dans Docker et ne nécessite donc pas CMake, `nvcc` ni un compilateur C++ sur l’hôte. Le script n’installe pas Docker ni le NVIDIA Container Toolkit. Après le build, il vérifie que le conteneur peut accéder au GPU; en cas d’échec, il s’arrête avant les téléchargements GGUF.

La première exécution construit l’image CUDA puis télécharge environ 1,2 Go de fichiers GGUF; les téléchargements interrompus peuvent reprendre à l’exécution suivante. Avec Docker Desktop, il faut activer l’accès GPU NVIDIA depuis l’intégration WSL. Pour tester cet accès séparément : `docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi`.

## Lancement

```bash
chmod +x run-opencode.sh
./run-opencode.sh
```

OpenCode utilise le fichier de configuration local `opencode.json` et sélectionne `llamacpp/lfm3-opencode` par défaut. Les modèles sont conservés dans `${XDG_CACHE_HOME:-~/.cache}/opencode-lora`. Modifier cet emplacement avec `OPENCODE_LORA_CACHE`; définir `BUILD_JOBS` pour ajuster le parallélisme de compilation (valeur par défaut : `2`). Docker conserve l’image compilée dans son cache.

La cible de compilation CUDA par défaut est `89` (compute capability 8.9, pour les GPU Ada Lovelace comme la RTX 4070 SUPER). Pour un autre GPU NVIDIA, fournir sa compute capability, par exemple `CUDA_ARCH=86 ./run-opencode.sh`.

Le cache KV reste en mémoire pendant la durée du serveur et n’est pas sauvegardé sur disque. À chaque redémarrage, le serveur repart donc avec un cache vide.

Dans OpenCode, exécuter `/kvcache` pour afficher l’état des slots et les tokens de prompt traités et réutilisés cumulés depuis le démarrage du serveur. Cette commande nécessite Python 3. Les métriques cumulées sont activées sur le serveur; elles ne mesurent pas l’occupation réelle de la VRAM.

Par défaut, le script construit et lance `Dockerfile`. Pour compiler directement sur l’hôte à la place, installer Git, CMake, un compilateur C++, `make` ou `ninja` et le CUDA Toolkit, puis lancer `BUILD_BACKEND=host ./run-opencode.sh`.

Le serveur écoute uniquement sur `127.0.0.1:8080` côté hôte. Son journal se trouve dans `llama-server.log`, dans le répertoire de cache. Si le port 8080 est déjà utilisé, arrêter l’autre service avant de réessayer.

## À propos de la VRAM

Le lanceur configure un contexte de 32k, un seul slot de requête, le déchargement de toutes les couches sur le GPU et un cache KV Q8. Le modèle prend en charge des contextes supérieurs, mais la consommation réelle dépend de la VRAM disponible, du pilote, de la compilation de llama.cpp et des autres applications. Si le serveur ne peut pas réserver assez de mémoire, réduire le contexte dans le Dockerfile, le lanceur et `opencode.json`. Le slot unique limite le traitement à une requête à la fois. Utiliser `/compact` dans OpenCode lorsque le contexte s’allonge.
# opencode_lora
