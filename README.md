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

La cible de compilation CUDA par défaut est `75` (compute capability 7.5, pour la T1200). Pour un autre GPU NVIDIA, fournir sa compute capability, par exemple `CUDA_ARCH=86 ./run-opencode.sh`.

Le script sauvegarde le KV du slot après la fermeture d’OpenCode et tente de le restaurer au prochain lancement. Le fichier est conservé dans `kv-cache/opencode-slot-0.bin`, sous le même répertoire de cache; il permet à llama.cpp de réutiliser un préfixe identique et peut accélérer le préremplissage. La restauration n’est utile qu’avec le même modèle/adaptateur et une version compatible de llama.cpp. En cas d’incompatibilité, un avertissement est affiché et le serveur démarre avec un cache vide. Le KV restauré occupe toujours de la VRAM : cette fonction n’augmente pas la mémoire disponible pour le contexte.

Par défaut, le script construit et lance `Dockerfile`. Pour compiler directement sur l’hôte à la place, installer Git, CMake, un compilateur C++, `make` ou `ninja` et le CUDA Toolkit, puis lancer `BUILD_BACKEND=host ./run-opencode.sh`.

Le serveur écoute uniquement sur `127.0.0.1:8080` côté hôte. Son journal se trouve dans `llama-server.log`, dans le répertoire de cache. Si le port 8080 est déjà utilisé, arrêter l’autre service avant de réessayer.

## À propos des 4 Go de VRAM

Le lanceur utilise un contexte de 16k, un seul slot de requête, le déchargement de toutes les couches sur le GPU et un cache KV Q8. Le slot unique réduit la mémoire KV totale réservée par rapport aux quatre slots par défaut, tout en conservant une fenêtre de 16k pour la requête active. Le serveur traite donc une seule requête à la fois. La consommation réelle de VRAM dépend du GPU, du pilote, de la compilation de llama.cpp et des autres applications; ces réglages ne garantissent pas que toute carte de 4 Go dispose d’assez de mémoire libre. Garder les conversations ciblées et utiliser `/compact` dans OpenCode lorsque le contexte s’allonge.
# opencode_lora
