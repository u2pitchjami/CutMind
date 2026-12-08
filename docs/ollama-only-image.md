# Image par défaut : dépendances Ollama

Le backend Transformers reste dans le code. Ses imports sont différés ; ses
bibliothèques ne sont pas installées dans cette variante. Les trois backends IA
(génération, normalisation et confidence) sont configurés sur Ollama dans l'image.

## Construire

```sh
docker build -t cutmind:ollama-only .
```

Sans argument, le Dockerfile utilise `requirements-ollama.txt` et configure les
backends IA sur `ollama`. Pour reconstruire le runtime Transformers :

```sh
docker build \
  --build-arg REQUIREMENTS_FILE=requirements.txt \
  --build-arg IA_BACKEND=transformers \
  -t cutmind:transformers .
```

`REQUIREMENTS_FILE` permet aussi de fournir un autre fichier de dépendances
présent dans le contexte Docker. `IA_BACKEND` sélectionne indépendamment le
backend par défaut.

Les versions des dépendances communes proviennent du verrou existant. Pour
régénérer le verrou allégé après une mise à jour :

```sh
.venv/bin/python -m piptools compile \
  --generate-hashes --allow-unsafe \
  --constraint requirements.txt \
  --output-file requirements-ollama.txt requirements-ollama.in
```

Configurer l'URL du serveur et les modèles Ollama comme pour le runtime actuel
(voir [keywords-ollama.md](keywords-ollama.md)). Les variables explicites du
conteneur priment sur les valeurs de l'image : vérifier que `KEYWORDS_BACKEND`,
`KEYWORD_NORMALIZER_BACKEND` et `CONFIDENCE_BACKEND` valent `ollama`.
Sélectionner Transformers sans ses dépendances produit une erreur explicative.

La base CUDA et les outils vidéo sont conservés pour FFmpeg et les traitements
vidéo locaux. Le serveur Ollama et le stockage de ses modèles sont extérieurs à
cette image.

## Mesure locale du 11 novembre 2026

Tailles Docker non compressées (`docker image inspect`, champ `Size`) :

| Image | Octets | Go décimaux |
| --- | ---: | ---: |
| `u2pitchjami/cutmind:keywords-ollama` existante | 20 250 874 134 | 20,25 |
| `cutmind:ollama-only` expérimentale | 4 395 113 295 | 4,40 |

Réduction observée : environ 15,86 Go, soit 78,3 %. Cette comparaison inclut deux
changements : le runtime Python allégé et l'exclusion du `.venv` local du contexte
Docker. L'image de référence contient `/app/.venv` (environ 7,8 Gio selon `du -sh`).
Le gain total ne doit donc pas être attribué uniquement au retrait de Torch.
Les mesures dépendent du contenu du dépôt et de la base lors de la construction.

## Vérification

```sh
.venv/bin/python -m pre_commit run --all-files
.venv/bin/python -m unittest discover -s tests

docker run --rm --network none \
  -v "$PWD/tests:/app/tests:ro" \
  cutmind:ollama-only python3 -m unittest discover -s tests

docker run --rm --network none cutmind:ollama-only python3 -m pip check
```

Les 41 tests passent sur l'hôte et dans l'image sans Torch, Transformers,
Sentence Transformers, Accelerate, BitsAndBytes et Qwen VL Utils. Les imports
réels des workers IA et confidence ont aussi été vérifiés dans un conteneur sans
réseau avec une configuration jetable. Ces contrôles utilisent des réponses
Ollama simulées ; le flow complet sur un segment réel reste à valider avec le
serveur et les modèles habituels.

L'image est construite localement ; aucun conteneur de production n'est remplacé
et aucune image n'est publiée.

Avec le backend Ollama, les mesures VRAM et les nettoyages de cache CUDA locaux
sont ignorés dans le worker, l'analyse des segments/batches et la confidence.
Le garde utilise Zabbix, sans dépendance à Prometheus. Pour Ollama, il contrôle
la charge et la température, sans imposer de VRAM libre minimale. Voir
[zabbix-gpu-guard.md](zabbix-gpu-guard.md) pour les paramètres du `.env`.
