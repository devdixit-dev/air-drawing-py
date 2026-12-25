#!/usr/bin/env bash
# Run after build_mobile.py. Include the local Android coach controls.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
root="$PWD"
sdk="${ANDROID_HOME:-$root/.cache/android}"
tools="${BUILD_TOOLS:-$sdk/build-tools/35.0.0}"
platform="${ANDROID_JAR:-$sdk/platforms/android-35/android.jar}"
if [[ ! -f "$platform" ]]; then
    tools="$sdk/tools/android-15"
    platform="$sdk/platform/android-35/android.jar"
fi
export JAVA_HOME="${JAVA_HOME:-$sdk/java/usr/lib/jvm/java-21-openjdk-amd64}"
export PATH="$JAVA_HOME/bin:$tools:$PATH"
export ANDROID_USER_HOME="$root/.android-local"
mkdir -p .cache
work=$(mktemp -d "$root/.cache/apk.XXXXXX")
trap 'rm -r -- "$work"' EXIT
mkdir -p "$work"/{assets,classes,res/drawable-nodpi}
cp mobile/icon192.png "$work/res/drawable-nodpi/astra.png"
cp phone/AstraChess.html "$work/assets/"
cp android/launcher.js android/screen.js "$work/assets/"
aapt2 compile --dir "$work/res" -o "$work/res.zip"
aapt2 link -I "$platform" --manifest android/AndroidManifest.xml -A "$work/assets" -o "$work/raw.apk" "$work/res.zip"
javac -encoding UTF-8 --release 8 -cp "$platform" -d "$work/classes" android/*.java
d8 --min-api 26 --lib "$platform" --output "$work" "$work"/classes/local/astra/chess/*.class
(cd "$work" && zip -q raw.apk classes.dex)
zipalign -f 4 "$work/raw.apk" "$work/aligned.apk"
(
    umask 077
    mkdir -p .android-local
    if [[ ! -f .android-local/astra.p12 ]]; then
        python3 -c 'import secrets;print(secrets.token_urlsafe(32))' >.android-local/pass
        keytool -genkeypair -keystore .android-local/astra.p12 -storetype PKCS12 -storepass:file .android-local/pass -alias astra -keyalg RSA -keysize 3072 -validity 10000 -dname 'CN=Astra Local'
    fi
)
apksigner sign --ks .android-local/astra.p12 --ks-pass file:.android-local/pass --v4-signing-enabled false --out phone/AstraChess.apk "$work/aligned.apk"
apksigner verify --verbose phone/AstraChess.apk
aapt dump permissions phone/AstraChess.apk
