#pragma once
#include <stdbool.h>
#include <stdint.h>

enum DiscResult { DISC_ERROR, DISC_EXISTING, DISC_IMPORTED };
typedef bool (*DiscProgress)(uint64_t done, uint64_t total);
enum DiscResult kfc_prepare_disc(const char *game, DiscProgress progress, char error[256]);
