#!/bin/sh
# Segmentator (DICOM -> segmentation .nrrd) sur un Mac (puce Apple, macOS 14+), en une ligne de Terminal :
#
#   curl -fsSL https://raw.githubusercontent.com/thomaslgiguere-tech/omfs-planner/main/tools/install_segmentator.sh | sh
#
# Chaque étape est sautée si elle est déjà faite ; relancer la ligne met l'application à jour.
#   1. vérifie le Mac ;
#   2. Segmentator.app (dernière Release GitHub) dans Applications. Téléchargée par curl, macOS ne la met pas en
#      quarantaine : elle s'ouvre comme une app de l'App Store, sans l'avertissement « développeur non identifié » ;
#   3. les outils d'IA, une seule fois par ordinateur, s'ils manquent : git (outils Xcode d'Apple), le projet
#      cloné dans ~/Projects/omfs-planner, puis segmentation/install.py (Python, modèles : ~15 Go). Une installation
#      déjà faite (OMFS Planner, Blender) est réutilisée telle quelle : rien n'est retéléchargé.
#
# Variables facultatives : OMFS_DIR (dossier du projet), SEGMENTATOR_APPS (dossier de l'app, défaut /Applications).
set -e

REPO_URL="https://github.com/thomaslgiguere-tech/omfs-planner.git"
ZIP_URL="https://github.com/thomaslgiguere-tech/omfs-planner/releases/latest/download/Segmentator.zip"
DIR="${OMFS_DIR:-$HOME/Projects/omfs-planner}"
APPS="${SEGMENTATOR_APPS:-/Applications}"
LOCATION="$HOME/Library/Application Support/OMFS Planner/installation.json"

say()  { printf '\n\033[1m==> %s\033[0m\n' "$1"; }
fail() { printf '\n\033[31mÉCHEC : %s\033[0m\n' "$1" >&2; exit 1; }

# --- 1. Le Mac ----------------------------------------------------------------------------------
say "1/3 Vérification du Mac"
[ "$(uname -s)" = "Darwin" ] || fail "macOS seulement"
[ "$(uname -m)" = "arm64" ] || fail "puce Apple (M1 ou plus récente) nécessaire"
MACOS_MAJOR=$(sw_vers -productVersion | cut -d. -f1)
[ "$MACOS_MAJOR" -ge 14 ] || fail "macOS 14 ou plus récent nécessaire (ce Mac : $(sw_vers -productVersion))"
echo "macOS $(sw_vers -productVersion), puce Apple : ok"

# --- 2. L'application ------------------------------------------------------------------------------
say "2/3 Segmentator.app"
if pgrep -xq Segmentator; then
    fail "Segmentator est ouvert : quittez-le (Cmd-Q ; une file en cours reprendra au prochain lancement), puis relancez la ligne"
fi
[ -w "$APPS" ] || APPS="$HOME/Applications"
mkdir -p "$APPS"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
curl -fL --progress-bar -o "$WORK/Segmentator.zip" "$ZIP_URL" || fail "téléchargement de Segmentator impossible"
ditto -x -k "$WORK/Segmentator.zip" "$WORK/app"
[ -d "$WORK/app/Segmentator.app" ] || fail "archive inattendue : Segmentator.app absent"
rm -rf "$APPS/Segmentator.app"
ditto "$WORK/app/Segmentator.app" "$APPS/Segmentator.app"
xattr -dr com.apple.quarantine "$APPS/Segmentator.app" 2>/dev/null || true
echo "installé : $APPS/Segmentator.app ($(defaults read "$APPS/Segmentator.app/Contents/Info.plist" CFBundleShortVersionString))"

# --- 3. Les outils d'IA ----------------------------------------------------------------------------
say "3/3 Outils d'IA (une seule fois par ordinateur)"
installed() {
    # installation.json written by install.py, else the usual folder (same search as the app)
    if [ -f "$LOCATION" ]; then
        PY=$(/usr/bin/plutil -extract python raw -o - "$LOCATION" 2>/dev/null || true)
        SEG=$(/usr/bin/plutil -extract segmentation raw -o - "$LOCATION" 2>/dev/null || true)
        [ -x "$PY" ] && [ -f "$SEG/segment.py" ] && [ -d "$SEG/model/Dataset111_453CT" ] && return 0
    fi
    [ -x "$DIR/segmentation/.venv/bin/python" ] && [ -d "$DIR/segmentation/model/Dataset111_453CT" ]
}
if installed; then
    echo "déjà installés : rien à télécharger"
else
    if ! xcode-select -p >/dev/null 2>&1; then
        echo "Une fenêtre d'Apple propose d'installer les outils de développement : cliquez Installer."
        xcode-select --install >/dev/null 2>&1 || true
        printf "en attente de la fin de l'installation"
        i=0
        until xcode-select -p >/dev/null 2>&1; do
            sleep 10; printf "."; i=$((i + 1))
            [ $i -lt 180 ] || fail "outils Xcode toujours absents après 30 min : relancez la ligne une fois installés"
        done
        echo
    fi
    if [ -d "$DIR/.git" ]; then
        git -C "$DIR" pull --ff-only || fail "mise à jour refusée : des fichiers ont été modifiés dans $DIR"
    else
        [ ! -e "$DIR" ] || fail "$DIR existe déjà et n'est pas un clone du projet (OMFS_DIR=autre/dossier pour choisir)"
        mkdir -p "$(dirname "$DIR")"
        git clone "$REPO_URL" "$DIR"
    fi
    echo "téléchargement des modèles (~15 Go, une seule fois) : comptez de 20 min à 1 h selon la connexion"
    /usr/bin/python3 -I "$DIR/segmentation/install.py" | grep -v '^AVANCE' \
        || fail "outils d'IA non installés : relancez la même ligne (les étapes faites sont sautées)"
fi

say "Terminé"
echo "Segmentator est dans $APPS (et dans le Launchpad). Glissez-y un export DICOM."
open "$APPS/Segmentator.app" || true
