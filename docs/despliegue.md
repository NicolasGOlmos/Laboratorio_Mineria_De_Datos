# Despliegue en un servidor Linux

Procedimiento para dejar la API corriendo en una maquina Linux con
Docker Engine y Docker Compose (sin Kubernetes). La imagen no se
construye en el servidor: se descarga de GHCR, publicada por el
pipeline de CI/CD.

Flujo completo:

    git push -> GitHub Actions -> pytest -> docker build -> GHCR
        -> docker pull -> servidor Linux -> docker compose up -d

## Entorno usado en este trabajo

| Item | Valor |
|---|---|
| Proveedor | Microsoft Azure (Azure for Students) |
| Maquina | Standard B2ls v2 (2 vCPU, 4 GiB RAM), disco de 30 GB |
| Sistema | Ubuntu Server 24.04 LTS |
| Acceso | SSH con clave (sin contraseña) |
| Firewall (NSG) | puerto 22 (SSH) y 8000 (API) abiertos solo a la IP del operador |

## 1. Preparar el servidor (una sola vez)

Instalar Docker Engine y el plugin de Compose desde el repositorio
oficial de Docker:

    sudo apt-get update
    sudo apt-get install -y ca-certificates curl
    sudo install -m 0755 -d /etc/apt/keyrings
    sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    sudo chmod a+r /etc/apt/keyrings/docker.asc
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
    sudo apt-get update
    sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
    sudo usermod -aG docker $USER      # cerrar sesion y volver a entrar

Verificar:

    docker --version
    docker compose version
    docker run --rm hello-world

Nota: pertenecer al grupo `docker` equivale a tener permisos de
administrador sobre la maquina.

Abrir en el firewall de la nube el puerto TCP 8000 (restringido a las
IP que deban consumir la API).

## 2. Obtener la configuracion

    git clone https://github.com/NicolasGOlmos/Laboratorio_Mineria_De_Datos.git churn
    cd churn

El servidor usa solo `docker-compose.yml` y el `.env`; el codigo de la
API viene dentro de la imagen.

## 3. Configurar el `.env`

    cp .env.example .env
    nano .env
    chmod 600 .env

Completar al menos:

| Variable | Valor |
|---|---|
| `MLFLOW_TRACKING_URI` | URL MLflow del repo en DagsHub |
| `MLFLOW_TRACKING_USERNAME` | usuario de DagsHub |
| `MLFLOW_TRACKING_PASSWORD` | token de DagsHub (se escribe a mano en el servidor) |
| `MODEL_NAME` | `customer-churn-classifier` |
| `MODEL_VERSION` | version fija del modelo (ej. `1`) |
| `API_IMAGE` | `ghcr.io/nicolasgolmos/laboratorio_mineria_de_datos:<tag>` |
| `LOG_LEVEL` | `INFO` |

Reglas: el `.env` nunca se sube al repositorio ni se copia a la
imagen; el token no se pega en chats ni en tickets; se usa un tag
explicito en `API_IMAGE` (`sha-xxxxxxx` o `1.0.0`) para saber
exactamente que version corre.

### Login en GHCR (solo si el paquete es privado)

Si la imagen es publica no hace falta. Si es privada, crear un token
personal de GitHub con permiso `read:packages` y ejecutar:

    echo "<TOKEN>" | docker login ghcr.io -u <usuario-github> --password-stdin

## 4. Levantar el servicio

    docker compose pull
    docker compose up -d --no-build
    docker compose ps

`--no-build` evita que Compose intente construir la imagen en el
servidor. El estado pasa de `health: starting` a `healthy` en menos de
un minuto.

## 5. Verificar

Desde el servidor:

    curl -i http://localhost:8000/health

Esperado: `200` con `"status":"ok"` y los campos de trazabilidad
(`model_version`, `run_id`, `git_commit`, `dataset_version`).

Desde otra maquina autorizada: `http://<IP-DEL-SERVIDOR>:8000/health`
y la documentacion interactiva en `http://<IP-DEL-SERVIDOR>:8000/docs`.

## 6. Actualizar a una version nueva

1. Esperar a que el pipeline termine en verde y publique la imagen
   (ver el tag en GitHub -> Packages).
2. Editar `API_IMAGE` en el `.env` con el tag nuevo.
3. Aplicar:

       docker compose pull
       docker compose up -d --no-build

4. Confirmar en `/health` que `git_commit` es el esperado.

**Rollback:** volver a poner en `API_IMAGE` el tag anterior y repetir
`docker compose pull && docker compose up -d --no-build`.

## Limitaciones conocidas

- El modelo se carga una sola vez, al arrancar. Si DagsHub no esta
  disponible en ese momento, la API queda `degraded` (`/health` y
  `/predict` responden 503, y el healthcheck de Docker marca el
  contenedor `unhealthy`) hasta que se reinicie el servicio.
- Un unico contenedor, sin balanceo ni alta disponibilidad.
- Sin HTTPS ni autenticacion en la API: el acceso se limita con el
  firewall de la nube.
