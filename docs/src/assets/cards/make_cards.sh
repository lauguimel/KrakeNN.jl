#!/bin/bash
# Regenerates the home-page card illustrations from the existing showcase
# animations and figures: crops away titles, axes and colour bars so each card
# shows the flow alone. Needs ffmpeg and ImageMagick (`magick`).
# Run from this folder: bash make_cards.sh
set -euo pipefail
S=../showcases
B=../../users/benchmarks

enc() { # enc <input> <crop w:h:x:y> <output.mp4>
  ffmpeg -v error -y -i "$1" \
    -vf "crop=$2,scale=960:-2:flags=lanczos,format=yuv420p" \
    -c:v libx264 -preset slow -crf 23 -movflags +faststart -an "$3"
}

# Animated cards (plot area only)
enc $S/vonkarman_re200_clean.gif 764:186:18:57    vortex_street.mp4
enc $S/rayleigh_benard_ra1e5.gif 640:314:70:44    rayleigh_benard.mp4
enc $S/cavity_re1000.gif         622:622:63:87    lid_cavity.mp4
enc $S/taylor_green_decay.gif    900:900:100:144  taylor_green.mp4

# Still cards
magick $S/hidden_obstacles_frame.png -crop 3100x1220+50+175 +repage \
  -resize 1280x -quality 82 hidden_obstacles.webp
magick $B/thermal-natural-convection-field.png -crop 896x896+222+116 +repage \
  -resize 960x -quality 82 heated_cavity.webp

# Posters (a late frame) for the animated cards, shown before the video loads
for v in vortex_street rayleigh_benard lid_cavity taylor_green; do
  ffmpeg -v error -y -sseof -0.5 -i $v.mp4 -frames:v 1 -q:v 4 ${v}_poster.jpg
done

# Cards cut from the PIV-fit animation: the viscosity-law panel (animated, the
# network converging) and the 3D duct (last frame).
P=$S/piv_fit_3d.gif
ffmpeg -v error -y -i $P \
  -vf "crop=485:303:605:445,scale=960:-2:flags=lanczos,format=yuv420p" \
  -c:v libx264 -preset slow -crf 23 -movflags +faststart -an network_law.mp4
ffmpeg -v error -y -sseof -0.3 -i network_law.mp4 -frames:v 1 -q:v 4 network_law_poster.jpg
magick "$P" -coalesce -delete 0--2 -crop 420x280+672+118 +repage \
  -resize 960x -quality 82 nn_duct.webp
