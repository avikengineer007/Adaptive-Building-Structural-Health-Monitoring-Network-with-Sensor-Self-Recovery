// ESP32 SHM Node Firmware (Stage 5) - Research Prototype
// Hardware: ESP32 + MEMS Accelerometer (I2C) + DS18B20 Temperature + ESP-NOW
#include <esp_now.h>
#include <WiFi.h>
#include <Wire.h>

#define NODE_ID 1
#define SAMPLE_RATE_HZ 200
#define RING_BUF_SIZE 256

typedef struct __attribute__((packed)) {
  uint8_t node_id;
  uint32_t seq;
  uint32_t timestamp_ms;
  float ax, ay, az;
  float temp_c;
} ShmPacket;

static ShmPacket ringBuf[RING_BUF_SIZE];
static volatile uint16_t bufHead = 0, bufTail = 0;
static uint32_t seqNum = 0;
static int64_t syncOffsetMs = 0;
static uint8_t gatewayMac[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static uint8_t relayMac[6]   = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static bool directLinkOk = true;

void pushRing(const ShmPacket &pkt) {
  uint16_t next = (bufHead + 1) % RING_BUF_SIZE;
  if (next != bufTail) {
    ringBuf[bufHead] = pkt;
    bufHead = next;
  }
}

void onDataSent(const uint8_t *mac_addr, esp_now_send_status_t status) {
  directLinkOk = (status == ESP_NOW_SEND_SUCCESS);
}

void setup() {
  Serial.begin(115200);
  WiFi.mode(WIFI_STA);
  Wire.begin();
  if (esp_now_init() != ESP_OK) {
    ESP.restart();
  }
  esp_now_register_send_cb(onDataSent);
  esp_now_peer_info_t peer = {};
  memcpy(peer.peer_addr, gatewayMac, 6);
  esp_now_add_peer(&peer);
}

void loop() {
  static uint32_t lastUs = 0;
  uint32_t nowUs = micros();
  if (nowUs - lastUs >= (1000000UL / SAMPLE_RATE_HZ)) {
    lastUs = nowUs;
    ShmPacket pkt;
    pkt.node_id = NODE_ID;
    pkt.seq = seqNum++;
    pkt.timestamp_ms = (uint32_t)(millis() + syncOffsetMs);
    // Placeholder: read I2C accelerometer & temperature sensor
    pkt.ax = 0.0f; pkt.ay = 0.0f; pkt.az = 1.0f; pkt.temp_c = 22.0f;

    const uint8_t *target = directLinkOk ? gatewayMac : relayMac;
    if (esp_now_send(target, (uint8_t *)&pkt, sizeof(pkt)) != ESP_OK) {
      pushRing(pkt);
    }
  }
}
