#!/bin/bash

# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

# Generate ALSA config for multiple cards upfront

ASOUND_CONF="$HOME/.asoundrc"

MAX_CARDS=10  # Number of cards
MAX_DEVICES=5 # Number of devices per card

# The shared microphone delivers audio in pieces of this length to every app that
# reads it. The library regroups them into the chunk size each app asks for, so
# a short piece only sets how soon the audio is available.
MIC_PERIOD_US=10000
# How much audio the shared microphone keeps for an app that is late in reading
MIC_BUFFER_US=500000

cat > "$ASOUND_CONF" << 'EOF'
# Auto-generated ALSA configurations for sound cards 0-9 each with devices 0-4
EOF

for CARD_NUM in $(seq 0 $((MAX_CARDS - 1))); do
  for DEV_NUM in $(seq 0 $((MAX_DEVICES - 1))); do
    cat >> "$ASOUND_CONF" << EOF

# Configuration for card $CARD_NUM, device $DEV_NUM
pcm.dsnoop_card_${CARD_NUM}_dev_${DEV_NUM}_mic {
    type dsnoop
    ipc_key $((1224 + CARD_NUM * 10 + DEV_NUM))
    ipc_key_add_uid true
    slave {
        pcm "hw:${CARD_NUM},${DEV_NUM}"
        period_time $MIC_PERIOD_US
        buffer_time $MIC_BUFFER_US
    }
}

pcm.plug_card_${CARD_NUM}_dev_${DEV_NUM}_mic {
    type plug
    slave.pcm "dsnoop_card_${CARD_NUM}_dev_${DEV_NUM}_mic"
}
EOF
  done
done

for CARD_NUM in $(seq 0 $((MAX_CARDS - 1))); do
  for DEV_NUM in $(seq 0 $((MAX_DEVICES - 1))); do
    cat >> "$ASOUND_CONF" << EOF

# Configuration for card $CARD_NUM, device $DEV_NUM
pcm.dmix_card_${CARD_NUM}_dev_${DEV_NUM}_spk {
    type dmix
    ipc_key $((1024 + CARD_NUM * 10 + DEV_NUM))
    ipc_key_add_uid true
    slave.pcm "hw:${CARD_NUM},${DEV_NUM}"
}

pcm.plug_card_${CARD_NUM}_dev_${DEV_NUM}_spk {
    type plug
    slave.pcm "dmix_card_${CARD_NUM}_dev_${DEV_NUM}_spk"
}
EOF
  done
done
