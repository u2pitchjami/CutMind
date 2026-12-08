# Source Zabbix pour le garde GPU

Le garde lit les métriques par l'API Zabbix 7.0. Zabbix est la source par défaut ;
le client Prometheus a été supprimé. Une autre valeur de `GPU_METRICS_BACKEND`
produit une erreur de configuration sans appel réseau.
Aucune dépendance Python supplémentaire n'est nécessaire.

Configuration du `.env` (unité brute `B` confirmée dans Zabbix) :

```dotenv
GPU_METRICS_BACKEND=zabbix
OLLAMA_GPU_GUARD=true
ZABBIX_API_URL=http://192.168.50.102/api_jsonrpc.php
ZABBIX_HOST=pipo-gpu
ZABBIX_API_TOKEN=
# Les valeurs brutes sont en octets et seront converties en Mio.
ZABBIX_GPU_MEMORY_UNIT=B
ZABBIX_GPU_MAX_AGE=90
ZABBIX_API_TIMEOUT=3
# Clés facultatives : ces valeurs sont les valeurs par défaut.
ZABBIX_GPU_FREE_KEY=gpu.free
ZABBIX_GPU_USED_KEY=gpu.used
ZABBIX_GPU_UTILIZATION_KEY=gpu.utilisation
ZABBIX_GPU_TEMPERATURE_KEY=gpu.temp
```

Le token doit permettre `item.get` et la lecture de l'hôte `pipo-gpu`.
L'adresse API a été vérifiée avec `apiinfo.version` : version retournée 7.0.22.
L'authentification utilise l'en-tête `Authorization: Bearer`.

Une seule requête lit `gpu.free`, `gpu.used`, `gpu.utilisation` et `gpu.temp`
pour l'hôte choisi. La mémoire est convertie en Mio ; utilisation et température
sont attendues en pourcentage et degrés Celsius. Les items doivent être actifs,
supportés, uniques et récents. La collecte affichée est de 30 secondes ; la
limite proposée est de 90 secondes. Une valeur absente, invalide ou périmée,
ou une erreur d'accès, fait refuser le lancement par le garde.

Pour Transformers : au moins 8192 Mio libres, utilisation au plus 50 %,
température au plus 82 °C. Pour Ollama : seuls les seuils de charge (50 %) et de
température (82 °C) sont appliqués. La VRAM libre ne bloque pas le lancement :
Ollama gère lui-même la mémoire et les modèles résidents. Le garde observe des mesures périodiques :
il ne réserve pas le GPU et ne garantit pas l'exclusion entre plusieurs clients.

La source Zabbix et le garde Ollama sont activés dans le `.env` de cet espace
de travail. Pour un déploiement distant, reporter ces réglages dans son `.env`
monté sous `/app/config/.env` ; les fichiers `.env` ne sont pas intégrés à l’image.
La lecture des métriques réelles a été vérifiée avec le token configuré.
`OLLAMA_GPU_GUARD=true` applique le garde avant le cycle de génération/normalisation
et avant la confidence Ollama. Sans cette option, Ollama contourne le garde.
Le backend Transformers utilise toujours le garde. En cas de refus, les segments
restent en attente pour un prochain cycle.

Références : [API Zabbix 7.0](https://www.zabbix.com/documentation/7.0/en/manual/api),
[item.get](https://www.zabbix.com/documentation/7.0/en/manual/api/reference/item/get).
