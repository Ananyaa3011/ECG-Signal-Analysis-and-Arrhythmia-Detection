/*
  ECG acquisition: AD8232 -> Arduino UNO built-in ADC (A0) -> USB serial, 360 Hz

  Sampling rate 360 Hz matches the training notebook (FS = 360, MIT-BIH).
  The UNO does NO filtering or ML. It only streams evenly timed raw samples.
  Filtering, R-peak detection, features and the Extra Trees model run in Python.

  Wiring (as built)
    AD8232 3.3V   -> UNO 3.3V
    AD8232 GND    -> UNO GND
    AD8232 OUTPUT -> UNO A0
    AD8232 LO-    -> UNO D11
    AD8232 LO+    -> UNO D10
    AD8232 SDN    -> UNO 3.3V   (SDN is active-low shutdown, so HIGH = running)

  Optional but recommended: connect UNO 3.3V pin to the AREF pin and set
  USE_AREF_3V3 to 1 below. This makes the ADC span 0-3.3 V (the AD8232's output
  range) instead of 0-5 V, giving ~50 % more resolution. Do not set it to 1
  unless AREF is actually wired to 3.3V.

  Serial output (115200 baud), one line per sample:
      <sample_counter>,<raw_adc_0_to_1023>,<leads_off>
  Example:  1042,517,0
  - sample_counter: 0..65535, wraps. Lets Python detect dropped samples.
  - leads_off: 1 if an electrode is disconnected, else 0.
*/

#define USE_AREF_3V3 0   // 0 = default 5 V reference, 1 = external 3.3 V on AREF

const uint8_t ECG_PIN      = A0;
const uint8_t LO_PLUS_PIN  = 10;
const uint8_t LO_MINUS_PIN = 11;

// Timer1 compare value for 360 Hz:
// 16 MHz / prescaler 8 = 2 MHz;  2,000,000 / 360 = 5555.6 -> OCR1A = 5555 - 1
// Actual rate = 2,000,000 / 5555 = 360.04 Hz (0.01 % error, negligible)
const uint16_t TIMER_TOP = 5554;

// Ring buffer between the ISR (producer) and loop() (consumer)
const uint8_t BUF_SIZE = 64;                 // power of two
volatile uint16_t bufRaw[BUF_SIZE];
volatile uint8_t  bufFlag[BUF_SIZE];
volatile uint8_t  head = 0;
volatile uint8_t  tail = 0;
volatile uint16_t overruns = 0;

uint16_t sampleCounter = 0;

ISR(TIMER1_COMPA_vect) {
  // ADC read takes ~112 us, which is fine inside the ISR. No Serial here.
  uint8_t next = (head + 1) & (BUF_SIZE - 1);
  if (next == tail) {            // buffer full: drop sample, remember it
    overruns++;
    return;
  }
  bufRaw[head]  = analogRead(ECG_PIN);
  bufFlag[head] = (digitalRead(LO_PLUS_PIN) == HIGH || digitalRead(LO_MINUS_PIN) == HIGH) ? 1 : 0;
  head = next;
}

void setupTimer360Hz() {
  noInterrupts();
  TCCR1A = 0;
  TCCR1B = 0;
  TCNT1  = 0;
  OCR1A  = TIMER_TOP;
  TCCR1B |= (1 << WGM12);   // CTC mode
  TCCR1B |= (1 << CS11);    // prescaler = 8
  TIMSK1 |= (1 << OCIE1A);  // enable compare-match interrupt
  interrupts();
}

void setup() {
  Serial.begin(115200);
  pinMode(LO_PLUS_PIN, INPUT);
  pinMode(LO_MINUS_PIN, INPUT);

#if USE_AREF_3V3
  analogReference(EXTERNAL);
#endif

  analogRead(ECG_PIN);      // dummy read to settle the ADC
  delay(500);               // let the AD8232 output settle
  setupTimer360Hz();
}

void loop() {
  while (tail != head) {
    uint16_t raw = bufRaw[tail];
    uint8_t  lo  = bufFlag[tail];
    tail = (tail + 1) & (BUF_SIZE - 1);

    Serial.print(sampleCounter++);
    Serial.print(',');
    Serial.print(raw);
    Serial.print(',');
    Serial.println(lo);
  }
}