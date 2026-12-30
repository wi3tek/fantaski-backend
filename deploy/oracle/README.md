# Wdrożenie FantaSKI Backend na Oracle Cloud Always Free (ARM64 Ampere A1)

Ten katalog zawiera gotowy pakiet produkcyjny dla maszyny **Oracle Cloud Always Free (VM.Standard.A1.Flex — ARM64/aarch64, do 4 OCPU i 24 GB RAM, 0 zł/mies., bez cold startów)**.

---

## 1. Porównanie konfiguracji: Render Free vs Oracle Cloud Always Free

| Zmienna / parametr | Render Free (512 MB RAM) | Oracle Always Free (Wariant A — zalecany) | Oracle Always Free (Wariant B — samodzielny scheduler) |
| :--- | :--- | :--- | :--- |
| `ENVIRONMENT` | `production` | `production` | `production` |
| `ENABLE_DEV_LOGIN` | `false` | `false` | `false` |
| `UVICORN_WORKERS` | `1` | **`2`** | `1` |
| `ENABLE_IN_PROCESS_SCHEDULER` | **`false`** (działa `sync-worker.yml`) | **`false`** (działa `sync-worker.yml`) | **`true`** (praca 24/7 bez jittera GH Actions) |
| `ALLOW_IN_PROCESS_PDF_PARSING` | `false` | `true` | `true` |
| `RUN_INDEX_SYNC_ON_STARTUP` | `false` | `false` | `false` |
| `CORS_ORIGINS` | `https://fantaski.skoki.workers.dev` | `https://fantaski.skoki.workers.dev` | `https://fantaski.skoki.workers.dev` |

> **Ważne:** Nie łącz `UVICORN_WORKERS=2` z `ENABLE_IN_PROCESS_SCHEDULER=true` w tym samym kontenerze — oba procesy Uvicorn uruchomiłyby własną pętlę `session_auto_refresh_loop` i dublowałyby zapytania do FIS/MongoDB.
> - Chcesz **2 workery API** → ustaw `ENABLE_IN_PROCESS_SCHEDULER=false` (cron obsługuje `.github/workflows/sync-worker.yml`, gdzie działa też trening PyTorch).
> - Chcesz **scheduler 24/7 w środku API** → ustaw `UVICORN_WORKERS=1` i `ENABLE_IN_PROCESS_SCHEDULER=true` (dla ruchu FantaSKI 1 worker async FastAPI spokojnie wystarcza, a przy 24 GB RAM nie ma ryzyka OOM).

---

## 2. Szybki start na Oracle Cloud (Ubuntu ARM64)

### A. Konfiguracja sieci i Dockera na VM
1. W panelu Oracle Cloud (**VCN → Security Lists → Ingress Rules**) otwórz porty TCP: `80` i `443` (source `0.0.0.0/0`).
2. Na maszynie VM odblokuj te same porty w `iptables`/`ufw` (Oracle Ubuntu domyślnie blokuje ruch na poziomie OS):
   ```bash
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
   sudo netfilter-persistent save
   ```
3. Zainstaluj Docker Engine + Compose plugin (wersja `arm64`):
   ```bash
   curl -fsSL https://get.docker.com | sh
   sudo usermod -aG docker $USER
   # wyloguj się i zaloguj ponownie
   ```

### B. Konfiguracja i uruchomienie
```bash
git clone <URL_REPO> fantaski-backend
cd fantaski-backend/deploy/oracle

cp .env.oracle.example .env
nano .env   # uzupełnij MONGO_URL, JWT_SECRET, API_DOMAIN, ACME_EMAIL itd.

# Zbuduj i uruchom API + Caddy (automatyczny HTTPS)
docker compose --profile caddy up -d --build

# Sprawdź status i logi
docker compose ps
docker compose logs -f api
```

### C. Domena i HTTPS (2 darmowe opcje)
1. **DuckDNS (najprościej):** utwórz subdomenę np. `fantaski-api.duckdns.org`, skieruj na publiczne IP instancji Oracle, wpisz w `.env` (`API_DOMAIN` i `ACME_EMAIL`). Caddy automatycznie wystawi i odnowi certyfikat Let's Encrypt.
2. **Cloudflare DNS / Proxy:** utwórz rekord `A` wskazujący na IP Oracle (proxy włączone, tryb SSL/TLS: **Full (strict)**). Caddy nadal obsłuży certyfikat HTTP-01/TLS-ALPN-01.
   *(Alternatywa bez otwierania portów 80/443 na Oracle: **Cloudflare Tunnel `cloudflared`** kierujący ruch bezpośrednio do `http://127.0.0.1:8000`.)*

### D. Budowanie obrazu multi-arch lokalnie (opcjonalnie)
```bash
cd fantaski-backend
docker buildx build --platform linux/amd64,linux/arm64 -t fantaski-backend:latest .
```

---

## 3. Checklista migracji z Render Free na Oracle Cloud (zero przestoju dla `fantaski.skoki.workers.dev`)

- [ ] **1. Przygotuj instancję Oracle** (`VM.Standard.A1.Flex`, Ubuntu 22.04/24.04 ARM64, 2–4 OCPU, 12–24 GB RAM).
- [ ] **2. Skonfiguruj MongoDB Atlas Network Access:** dodaj publiczny adres IP maszyny Oracle (lub tymczasowo zostaw `0.0.0.0/0` tylko jeśli używasz już silnego hasła; docelowo ogranicz do IP Oracle + GitHub Actions).
- [ ] **3. Uruchom kontener na Oracle** z **dokładnie tym samym** `MONGO_URL`, `MONGO_DB_NAME`, `JWT_SECRET` i `GOOGLE_CLIENT_ID` co na Renderze — dzięki temu użytkownicy **nie zostaną wylogowani** w trakcie przełączania!
- [ ] **4. Zweryfikuj indeksy** (jednorazowo przy pierwszym starcie, gdy `RUN_INDEX_SYNC_ON_STARTUP=false`):
  ```bash
  docker compose exec api python -m app.scripts.setup_indexes
  ```
- [ ] **5. Przetestuj nowy endpoint HTTPS** równolegle ze starym Renderem:
  - `curl -fsS https://<API_DOMAIN>/health` → `{"status":"ok","service":"FantaSKI API"}`
  - sprawdź `/stats/form-data`, `/prediction/available-athletes` oraz nagłówek `Access-Control-Allow-Origin: https://fantaski.skoki.workers.dev`.
  - sprawdź logi (`docker compose logs --tail=50 api`) — brak błędów połączenia z MongoDB i brak `torch`.
- [ ] **6. Przełącz frontend (`fantaski.skoki.workers.dev`)**:
  - zmień `VITE_API_URL` na `https://<API_DOMAIN>` i zrób redeploy frontendu na Cloudflare Workers.
  - Render Free nadal działa w tle przez **48 godzin** jako bezpieczny fallback (stare sesje/otwarte karty przeglądarki działają bez błędu).
- [ ] **7. Zrób szybki smoke test na żywo:** logowanie Google, LIVE, Prognozy AI, Fantasy PK, Draft, eksport Excel.
- [ ] **8. Po 48 h bez błędów:** zatrzymaj usługę na Render Free (nie usuwaj projektu od razu — zachowaj go tydzień jako rollback).

---

## 4. MongoDB Atlas vs lokalne MongoDB na Oracle Cloud

| Kryterium | MongoDB Atlas (M0 Free — obecny) | Lokalne MongoDB na Oracle (`--profile mongo`) |
| :--- | :--- | :--- |
| **Koszt** | 0 zł (do 512 MB danych) | 0 zł (dysk Block Volume Oracle do 200 GB) |
| **Zapas miejsca** | Obecna baza ma ~37 MB (ponad **13x zapasu** w M0) | Praktycznie brak limitu |
| **Backupy i bezpieczeństwo** | Zarządzane przez Atlas (mniejsze ryzyko utraty danych) | **Na Twojej głowie** (`mongodump` na cron + eksport poza VM!) |
| **Dostęp z GitHub Actions (`sync-worker.yml`)** | Działa od razu przez `mongodb+srv://` | Wymaga wystawienia portu 27017/TLS lub VPN/WireGuard (większa powierzchnia ataku) |
| **Latencja z API** | ~20–60 ms (region UE) | < 1 ms (lokalna sieć Dockera) |
| **Aktualizacje i utrzymanie** | Zero administracji | Sam odpowiadasz za upgrade'y, monitoring dysku i OOM |

### Rekomendacja dla FantaSKI
**Zostań przy MongoDB Atlas** przynajmniej w pierwszym etapie migracji:
1. Rozmiar bazy (`~37 MB`) to zaledwie ~7% limitu Atlas M0 (512 MB) — realnie wystarczy jeszcze na lata sezonów.
2. Migracja z Render na Oracle jest dzięki temu **banalna i bezprzestojowa** (obie instancje API i `sync-worker.yml` współdzielą jedną bazę w czasie przełączania).
3. Nie musisz wystawiać bazy MongoDB do internetu dla GitHub Actions ani utrzymywać ręcznych backupów.

**Kiedy rozważyć lokalne MongoDB na Oracle?** Dopiero gdy baza zbliży się do 400 MB albo gdy przeniesiesz również cyklicznego workera (`sync-worker.yml`) całkowicie na Oracle i skonfigurujesz automatyczny dzienny `mongodump` wysyłany poza maszynę (np. Cloudflare R2 / Backblaze B2).
