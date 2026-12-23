#!/bin/sh
# TalkAway - setup for Mac and Linux. Run it again to update.
#
#   curl -LsSf https://raw.githubusercontent.com/Ruuuuuubi/talkaway/main/install.sh | sh
#
# It downloads TalkAway to the folder "TalkAway" in your home folder, installs the Python packages
# there, and adds TalkAway to your apps. It needs no administrator rights. The one exception: some
# Linux computers miss a small sound package, and the script asks before it installs that.
# Started from a downloaded copy of the project, it uses that folder instead.
# The speech and translation models download on the first start (1.5 to 4.5 GB).
set -eu

ARCHIVE="${TALKAWAY_ARCHIVE:-https://github.com/Ruuuuuubi/talkaway/archive/refs/heads/main.tar.gz}"

say() { printf '%s\n' "$@"; }
fail() { printf '\n%s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

fetch() {  # fetch URL FILE
    if have curl; then curl -LsSf "$1" -o "$2"
    elif have wget; then wget -q "$1" -O "$2"
    else fail "This needs curl or wget. Install one of them with your package manager, then run this again."
    fi
}

is_project() { [ -f "$1/pyproject.toml" ] && grep -q '^name = "talkaway"' "$1/pyproject.toml"; }

check_computer() {
    case "$(uname -s)" in
        Darwin)
            SYSTEM=mac
            [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ] ||
                fail "TalkAway needs a Mac with an Apple chip (M1 or newer). This Mac has an Intel processor."
            version="$(sw_vers -productVersion)"
            [ "${version%%.*}" -ge 14 ] || fail "TalkAway needs macOS 14 or newer. This Mac has macOS $version." ;;
        Linux)
            SYSTEM=linux
            case "$(uname -m)" in
                x86_64 | aarch64) ;;
                *) fail "TalkAway needs a 64-bit Intel, AMD or ARM processor. This one is $(uname -m)." ;;
            esac ;;
        *) fail "This script is for Mac and Linux. On Windows, double-click 'Install TalkAway'." ;;
    esac
    for tool in tar gzip awk; do
        have "$tool" || fail "This needs $tool. Install it with your package manager, then run this again."
    done
}

find_folder() {  # sets DIR: this copy of the project, or a fresh download
    here="$(cd "$(dirname "$0")" 2>/dev/null && pwd)" || here=""
    if [ -n "$here" ] && [ -f "$here/install.sh" ] && is_project "$here"; then
        DIR="$here"
        say "Step 1 of 3: using this copy of TalkAway ($DIR)"
        return
    fi
    DIR="$HOME/TalkAway"
    if [ -e "$DIR" ] && ! is_project "$DIR"; then
        fail "There is already something else at $DIR. Rename it, then run this again."
    fi
    if [ -e "$DIR/.git" ]; then
        fail "$DIR is a Git copy. Update it with 'git pull', then run 'sh install.sh' in that folder."
    fi
    say "Step 1 of 3: downloading TalkAway to $DIR ..."
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT
    fetch "$ARCHIVE" "$tmp/talkaway.tar.gz" || fail "The download failed. Check the internet connection and run this again."
    mkdir "$tmp/new"
    tar -xzf "$tmp/talkaway.tar.gz" -C "$tmp/new" --strip-components 1
    is_project "$tmp/new" || fail "The download is not complete. Run this again."
    mkdir -p "$DIR"
    rm -rf "$DIR/src"  # an update must not leave old program files behind
    cp -R "$tmp/new/." "$DIR/"
}

find_uv() {  # sets UV: the Python manager
    for UV in "$(command -v uv 2>/dev/null || true)" "$DIR/.uv/uv" "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv" \
        /opt/homebrew/bin/uv; do
        [ -n "$UV" ] && [ -x "$UV" ] && return
    done
    # Into the TalkAway folder, so nothing else on this computer changes.
    script="$(mktemp)"
    fetch https://astral.sh/uv/install.sh "$script" || fail "The download of uv failed. Check the internet connection and run this again."
    if ! UV_UNMANAGED_INSTALL="$DIR/.uv" sh "$script" > "$script.log" 2>&1; then
        tail -n 5 "$script.log" >&2
        fail "uv (the Python manager) could not be installed. The reason is above."
    fi
    rm -f "$script" "$script.log"
    UV="$DIR/.uv/uv"
}

add_linux_app() {
    apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
    mkdir -p "$apps"
    cat > "$apps/talkaway.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=TalkAway
Comment=Talk with someone who speaks another language
Exec="$DIR/.venv/bin/talkaway-gui"
Icon=$DIR/docs/logo/talkaway-512.png
Terminal=false
Categories=Utility;AudioVideo;
Keywords=translate;translator;speech;language;
EOF
    if have update-desktop-database; then update-desktop-database "$apps" >/dev/null 2>&1 || true; fi
}

# A real Mac app around the program: it has the icon, asks for the microphone, and quits like any app.
add_mac_app() {
    app="$HOME/Applications/TalkAway.app"
    mkdir -p "$HOME/Applications"
    rm -rf "$app"
    src="$(mktemp)"
    cat > "$src" <<'EOF'
global serverPid

on run
	set starter to quoted form of (POSIX path of (path to resource "start.sh"))
	set serverPid to do shell script "/bin/sh " & starter & " >/dev/null 2>&1 & echo $!"
end run

on reopen
	open location "http://127.0.0.1:7860"
end reopen

on idle
	try
		do shell script "kill -0 " & serverPid
	on error
		quit
	end try
	return 2
end idle

on quit
	try
		do shell script "kill " & serverPid
	end try
	continue quit
end quit
EOF
    osacompile -s -l AppleScript -o "$app" "$src" || fail "The TalkAway app could not be made."
    rm -f "$src"
    res="$app/Contents/Resources"
    # shellcheck disable=SC2016  # TALKAWAY_ARGS is read when the app starts
    printf '#!/bin/sh\nexec "%s" $TALKAWAY_ARGS\n' "$DIR/.venv/bin/talkaway-gui" > "$res/start.sh"

    icon="$(basename "$(find "$res" -maxdepth 1 -name '*.icns' | head -n 1)")"
    [ -n "$icon" ] || icon=applet.icns
    sips -s format icns "$DIR/docs/logo/talkaway-512.png" --out "$res/$icon" >/dev/null 2>&1 || true
    rm -f "$res/Assets.car"

    plist="$app/Contents/Info.plist"
    set_key() {
        /usr/libexec/PlistBuddy -c "Set :$1 $2" "$plist" 2>/dev/null || /usr/libexec/PlistBuddy -c "Add :$1 string $2" "$plist"
    }
    /usr/libexec/PlistBuddy -c "Delete :CFBundleIconName" "$plist" 2>/dev/null || true
    set_key CFBundleIdentifier io.github.ruuuuuubi.talkaway
    set_key CFBundleName TalkAway
    set_key NSMicrophoneUsageDescription "TalkAway listens to translate what you say. The sound stays on this Mac."
    chmod -R a-w "$res/Scripts"  # the app must not change itself: that would break its signature
    codesign --force --deep --sign - "$app" 2>/dev/null || fail "The TalkAway app could not be signed."
}

# Only Linux: Mac and Windows get this sound library with the packages.
check_sound() {
    if [ "$SYSTEM" = mac ] || PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null | grep -q libportaudio; then return; fi
    if have apt-get; then cmd="apt-get install -y libportaudio2"
    elif [ -e /run/ostree-booted ]; then cmd="rpm-ostree install portaudio"
    elif have dnf; then cmd="dnf install -y portaudio"
    elif have pacman; then cmd="pacman -S --noconfirm portaudio"
    elif have zypper; then cmd="zypper install -y libportaudio2"
    else
        say "" "One sound package is missing: install PortAudio with your package manager."
        return
    fi
    say "" "One small sound package is missing (PortAudio). Calls and subtitles need it, and on some computers the microphone too."
    if have sudo && (: < /dev/tty) 2>/dev/null; then
        printf 'Install it now? This asks for your password. [Y/n] '
        read -r answer < /dev/tty || answer=n
        # shellcheck disable=SC2024,SC2086  # cmd is a command with its arguments; the user owns the terminal
        case "$answer" in
            [nN]*) ;;
            *) sudo $cmd < /dev/tty && return ;;
        esac
    fi
    say "To install it later, run:  sudo $cmd"
}

main() {
    say "" "TalkAway setup" ""
    check_computer
    find_folder
    say "Step 2 of 3: installing the packages (about 600 MB, a few minutes the first time) ..."
    find_uv
    "$UV" sync --locked --no-dev --directory "$DIR" ||
        fail "Installing the packages failed. Check the internet connection and run this again."
    [ -x "$DIR/.venv/bin/talkaway-gui" ] || fail "The app starter was not made ($DIR/.venv/bin/talkaway-gui)."
    say "Step 3 of 3: adding TalkAway to your apps ..."
    if [ "$SYSTEM" = mac ]; then
        add_mac_app
        where="Open TalkAway from Spotlight (Cmd + Space) or the Applications folder in your home folder."
    else
        add_linux_app
        where="Open TalkAway from your app menu."
    fi
    check_sound
    say "" "Done. $where"
    say "The first start downloads the speech and translation models (1.5 to 4.5 GB) and opens in your browser."
}

main "$@"
