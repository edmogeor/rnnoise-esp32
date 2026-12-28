get_filename_component(rnnoise ${CMAKE_CURRENT_LIST_DIR}/../.. ABSOLUTE)
get_filename_component(rnnoise ${rnnoise} NAME)
idf_component_register(SRCS main.c PRIV_REQUIRES ${rnnoise} heap esp_psram)
