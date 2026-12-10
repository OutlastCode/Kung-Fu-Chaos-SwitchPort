/* Kung Fu Chaos runtime defaults. Explicit user settings still win. */
#ifndef KFC_RECOMP_ENV_GAME_H
#define KFC_RECOMP_ENV_GAME_H
#define RECOMP_ENV_GAME_DEFAULTS(D) \
    D(RT_ALIAS_CHECK, "0") \
    D(USB_NDP, "4") \
    D(USB_PORT, "2")
#endif
