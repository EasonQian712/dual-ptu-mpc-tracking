#include <WiFiS3.h>

// Version 2 - Herjan Barkman
// Added stepper motor functionality. 

#include <ServoEasing.hpp>
#include <SPI.h>
#include <WiFiS3.h>
#include <AccelStepper.h>
#include <stdlib.h>

// Servo Motor Configuration 1 Black 2 Red
ServoEasing Servo_Rotatif_1, Servo_Translatif_1;
ServoEasing Servo_Rotatif_2, Servo_Translatif_2;

// Pins for the stepper motor
const int stepPin_1 = 2;
const int dirPin_1 = 3;
const int stepPin_2 = 4;
const int dirPin_2 = 5;

// Engine parameter setup
const float stepAngle = 1.8; 
const int stepsPerRevolution = 360 / stepAngle; 
const float pulleyDiameter = 1.6; //Cm
const float pulleyCircumference = 3.14159 * pulleyDiameter;
float distanceToMove;

// Definition of the stepper motor
AccelStepper stepper_1(AccelStepper::DRIVER, stepPin_1, dirPin_1);
AccelStepper stepper_2(AccelStepper::DRIVER, stepPin_2, dirPin_2);
// unit is steps
int max_range = 800;
int min_range = 0;


// Parameters for the two stepper motors. 
int init_position_step1;
int init_position_step2;

int step_command1=0;
int step_command2=0;

// WiFi configuration
char ssid[] = "MOCAPwifi";
char pass[] = "u2R@7036";
int i = 0;

int status = WL_IDLE_STATUS;
// Black system
int initial_pan1 = 45;
int initial_tilt1 = 15;
// Red system
int initial_pan2 = 120;
int initial_tilt2 = 0;

int lastPositionRotatif_1 = initial_pan1; // Black system
int lastPositionTranslatif_1 = initial_tilt1;
int lastPositionRotatif_2 = initial_pan2; // Red system
int lastPositionTranslatif_2 = initial_tilt2;

// Parameters for the two pan-tilt units. 
int max_pan1 = initial_pan1+135;
int min_pan1 = initial_pan1-45;
int max_tilt1 = initial_tilt1+45;
int min_tilt1 = initial_tilt1-45;

int max_pan2 = initial_pan2+60;
int min_pan2 = initial_pan2-120;
int max_tilt2 = initial_tilt2+45;
int min_tilt2 = initial_tilt2-45;
// save the angle change of the command received from the client
float command_pan1 = 0;
float command_tilt1 = 0;

float command_pan2 = 0;
float command_tilt2 = 0;

WiFiServer server(5000);
// Hardware initialization, Wifi connection and Servo Reset
void setup() 
{
   
  // Servo pin lay out
  Servo_Rotatif_1.attach(9, initial_pan1);
  Servo_Translatif_1.attach(10, initial_tilt1);
  Servo_Rotatif_2.attach(11, initial_pan2);
  Servo_Translatif_2.attach(12, initial_tilt2);
  
  // Set the servo's easing mode and go to the initial position.
  Servo_Rotatif_1.setEasingType(EASE_SINE_IN_OUT);
  Servo_Rotatif_1.easeTo(initial_pan1,50);
  Servo_Translatif_1.setEasingType(EASE_SINE_IN_OUT);
  Servo_Translatif_1.easeTo(initial_tilt1,50);
  Servo_Rotatif_2.setEasingType(EASE_SINE_IN_OUT);
  Servo_Rotatif_2.easeTo(initial_pan2,50);
  Servo_Translatif_2.setEasingType(EASE_SINE_IN_OUT);
  Servo_Translatif_2.easeTo(initial_tilt2,50);

  Serial.begin(115200);
  /*
  stepper_2.moveTo(0); 

              while ((stepper_2.distanceToGo() != 0) && (stepper_2.currentPosition() < 800) && (stepper_2.currentPosition() >= 0)) { // 875 which is also 22 (cm) distance
                stepper_2.run();
              }
  stepper_1.moveTo(0); 

              while ((stepper_2.distanceToGo() != 0) && (stepper_2.currentPosition() < 800) && (stepper_2.currentPosition() >= 0)) { // 875 which is also 22 (cm) distance
                stepper_2.run();
              }
              */
  // Engine speed and acceleration initialization
  stepper_1.setMaxSpeed(7146); // Should be 7146
  stepper_1.setAcceleration(7146/2);
  stepper_2.setMaxSpeed(7146); // Should be 7146
  stepper_2.setAcceleration(7146/2);

  // Define the initial direction
  pinMode(dirPin_1, OUTPUT);
  pinMode(dirPin_2, OUTPUT);

  
  // Define the initial position
  init_position_step1=stepper_1.currentPosition();
  init_position_step2=stepper_2.currentPosition();
  Serial.println("Inital stepper 1: "+ String(init_position_step1));
  Serial.println("Inital stepper 2: "+ String(init_position_step2));
  
  // Attempt to connect to WiFi network
  while (status != WL_CONNECTED) 
  {
    Serial.println("Trying to connect to the WiFi network...");
    status = WiFi.begin(ssid, pass);
    delay(1000);
  }
  // Start the TCP server
  server.begin();
  Serial.print("Server started on port 5000");
  Serial.print("IP address: ");
  delay(1000);
  Serial.println(WiFi.localIP());

  // Detach servos to prevent initial movement
  //Servo_Rotatif_1.detach();
  //Servo_Translatif_1.detach();
  //Servo_Rotatif_2.detach();
  //Servo_Translatif_2.detach();
  Serial.println("Current initial angles for PTU 1: " + String(lastPositionRotatif_1) + ", " + String(lastPositionTranslatif_1)); 
  Serial.println("Current initial angles for PTU 2: " + String(lastPositionRotatif_2) + ", " + String(lastPositionTranslatif_2));
}


void loop() {
  WiFiClient client = server.available();
   
  if (client) {
    while (client.connected()) {
      i = i + 1; 
      if (i > 100){
        Serial.println(WiFi.localIP());
        i = 0;
      }
      if (client.available()) {
        
        // Read the TCP customer’s order
        String command = client.readStringUntil('\r');
        command.trim(); // Remove leading and trailing whitespace from the string.
        // Ask for current Servo angles
        if (command == "send angles") {
          Serial.println("Angles requested.");
          //Servo_Rotatif_1.attach(9, lastPositionRotatif_1+1);
          //Servo_Translatif_1.attach(10, lastPositionTranslatif_1+1);
          //Servo_Rotatif_2.attach(11, lastPositionRotatif_2+1);
          //Servo_Translatif_2.attach(12, lastPositionTranslatif_2+1);
          // Send current angles to client
          // delay(200);
          // String positions = String(Servo_Rotatif_1.read()) + ";" + String(Servo_Translatif_1.read()) + ";" + String(Servo_Rotatif_2.read()) + ";" + String(Servo_Translatif_2.read());
          String positions = String(lastPositionRotatif_1) + ";" + String(lastPositionTranslatif_1) + ";" + String(lastPositionRotatif_2) + ";" + String(lastPositionTranslatif_2);
          client.println(positions);
          Serial.println("Angles sent.");

          //Servo_Rotatif_1.detach();
          //Servo_Translatif_1.detach();
          //Servo_Rotatif_2.detach();
          //Servo_Translatif_2.detach();
        } else if (command.indexOf(';') != -1) { // Control command

          Serial.println("Commands received.");
          
          // Separation indexes to find ';'
          int separatorIndex1 = command.indexOf(';');
          int separatorIndex2 = command.indexOf(';', separatorIndex1 + 1);
          int separatorIndex3 = command.indexOf(';', separatorIndex2 + 1);
          // int separatorIndex4 = command.indexOf(';', separatorIndex3 + 1);
          // int separatorIndex5 = command.indexOf(';', separatorIndex4 + 1);

          // Extraction of the four parts of the message
          String part1 = command.substring(0, separatorIndex1);
          String part2 = command.substring(separatorIndex1 + 1, separatorIndex2);
          String part3 = command.substring(separatorIndex2 + 1, separatorIndex3);
          String part4 = command.substring(separatorIndex3 + 1);

          // Convert String to Int/Float
          int value1 = part1.toInt();
          int value2 = part2.toInt();
          float value3 = part3.toFloat();
          float value4 = part4.toFloat();

          // If first value is PTU value (1) start controlling PTU's
          if (value1 == 1) {
            
            // PTU 1 Black system
            if (value2 == 1) { 
              
              //delay(50);
              Serial.println("Current initial angles for PTU 1: " + String(lastPositionRotatif_1) + ", " + String(lastPositionTranslatif_1));  
              command_pan1 = lastPositionRotatif_1 + round(value3); // Current pan + delta pan
              command_tilt1 = lastPositionTranslatif_1 + round(value4); // Current tilt + delta tilt

              //command_pan1 = round(value3);
              //command_tilt1 = round(value4);
              
              // Limit the pan/tilt values
              if (command_pan1 > max_pan1)
              {
                command_pan1 = max_pan1;
                Serial.println("PTU 1: Max. pan reached.");
              }
              else if (command_pan1 < min_pan1){
                command_pan1 = min_pan1;
                Serial.println("PTU 1: Min. pan reached.");
              }

              if (command_tilt1 > max_tilt1)
              {
                command_tilt1 = max_tilt1;
                Serial.println("PTU 1: Max. tilt reached.");
              }
              else if (command_tilt1 < min_tilt1){
                command_tilt1 = min_tilt1;
                Serial.println("PTU 1: Min. tilt reached.");
              }

              Serial.println("PTU 1: Commands pan " + String(command_pan1) + " tilt: " + String(command_tilt1));

              // Actual control of the PTU
              if (lastPositionRotatif_1 != command_pan1) { // Only move pan if not the same as last command
                Servo_Rotatif_1.setEasingType(EASE_SINE_IN_OUT);
                Servo_Rotatif_1.easeTo(command_pan1,450);
              }
              else {
                Serial.println("PTU 1: Already in pan position.");
              }
              
              if (lastPositionTranslatif_1 != command_tilt1) { // Only move tilt if not the same as last command
                Servo_Translatif_1.setEasingType(EASE_SINE_IN_OUT);
                Servo_Translatif_1.easeTo(command_tilt1,450);
              }
              else {
                Serial.println("PTU 1: Already in tilt position.");
              }
              
              
              lastPositionRotatif_1=command_pan1; // Update last pan command
              lastPositionTranslatif_1=command_tilt1; // Update last tilt command
              delay(100);
              
            }
            
            // PTU 2 Red system
            else if (value2 == 2) {
              
              //delay(50);
              Serial.println("Current initial angles for PTU 2: " + String(lastPositionRotatif_2) + ", " + String(lastPositionTranslatif_2));  
              
              command_pan2 =  lastPositionRotatif_2 + round(value3);
              command_tilt2 =  lastPositionTranslatif_2 + round(value4);
              
              if (command_pan2 > max_pan2)
              {
                command_pan2 = max_pan2;
                Serial.println("PTU 2: Max. pan reached.");
              }
              else if (command_pan2 < min_pan2){
                command_pan2 = min_pan2;
                Serial.println("PTU 2: Min. pan reached.");
              }

              if (command_tilt2 > max_tilt2)
              {
                command_tilt2 = max_tilt2;
                Serial.println("PTU 2: Max. tilt reached.");
              }
              else if (command_tilt2 < min_tilt2){
                command_tilt2 = min_tilt2;
                Serial.println("PTU 2: Min. tilt reached.");
              }

              Serial.println("PTU 2: Commands pan " + String(command_pan2) + " tilt: " + String(command_tilt2));

              
              if (lastPositionRotatif_2 != command_pan2) {
                //Servo_Rotatif_2.attach(11,lastPositionRotatif_2+1);
                //Servo_Translatif_2.attach(12,lastPositionTranslatif_2+1);
                Servo_Rotatif_2.setEasingType(EASE_SINE_IN_OUT);
                Servo_Rotatif_2.easeTo(command_pan2,450);
              }
              else {
                Serial.println("PTU 2: Already in pan position.");
              }
              
              if (lastPositionTranslatif_2 != command_tilt2) {
                Servo_Translatif_2.setEasingType(EASE_SINE_IN_OUT);
                Servo_Translatif_2.easeTo(command_tilt2,450);
              }
              else {
                Serial.println("PTU 2: Already in tilt position.");
              }
              
              lastPositionRotatif_2=command_pan2;
              lastPositionTranslatif_2=command_tilt2;
              delay(100);
              
            }

          }
          else if (value1 == 2){ // Control the steppers
            if (value2 == 1) {
              Serial.println("Stepper 1: Received command: "+ String(value3));
              Serial.println("Stepper 1: Current postion: " + String(stepper_1.currentPosition()));

              
              distanceToMove = -round(value3);  // Negative due to the frame
              
              long stepsToMove = (distanceToMove / pulleyCircumference) * stepsPerRevolution; // Convert distanceToMove to StepsToMove

              
              // Mechanical limits
              if (stepsToMove >= (max_range - stepper_1.currentPosition())){
                Serial.println("Stepper 1: Steps to move clipped to maximum range.");
                stepsToMove = max_range-stepper_1.currentPosition();
              }

              if (stepsToMove <= (min_range - stepper_1.currentPosition())){ 
                Serial.println("Stepper 1: Steps to move clipped to minimum range.");
                stepsToMove = min_range - stepper_1.currentPosition();
              }
            
              
              Serial.println("Stepper 1: Steps to move "+ String(stepsToMove));
              stepper_1.moveTo(stepper_1.currentPosition() + stepsToMove);

              /*
              // Compensate pan:
              command_pan1 = lastPositionRotatif_1 + atan(distanceToMove/distanceToObject);
              Serial.println("Pan 1: compensation command:" + String(command_pan1));
              Servo_Rotatif_1.setEasingType(EASE_SINE_IN_OUT);
              Servo_Rotatif_1.easeTo(command_pan1, 200);
              lastPositionRotatif_1 = command_pan1;
              delay(100);
              */
              // Actual Control of Steppers
              while ((stepper_1.distanceToGo() != 0) && (stepper_1.currentPosition() < 800) && (stepper_1.currentPosition() >= 0)) { // 913 which  is 22 (cm) distance
                stepper_1.run();
              }
            }
            else if (value2 == 2) {
              Serial.println("Stepper 2: Received command: "+ String(value3));
              Serial.println("Stepper 2: Current postion: " + String(stepper_2.currentPosition()));

              
              distanceToMove = round(value3);
              long stepsToMove = (distanceToMove / pulleyCircumference) * stepsPerRevolution;

              // Mechanical limits
              if (stepsToMove >= (max_range - stepper_2.currentPosition())){
                Serial.println("Stepper 2: Steps to move clipped to maximum range.");
                stepsToMove = max_range-stepper_2.currentPosition();
              }

              if (stepsToMove <= (min_range - stepper_2.currentPosition())){ 
                Serial.println("Stepper 2: Steps to move clipped to minimum range.");
                stepsToMove = min_range - stepper_2.currentPosition();
              }
              
              Serial.println("Stepper 2: Steps to move "+ String(stepsToMove));
              stepper_2.moveTo(stepper_2.currentPosition() + stepsToMove); 

              while ((stepper_2.distanceToGo() != 0) && (stepper_2.currentPosition() < 800) && (stepper_2.currentPosition() >= 0)) { // 875 which is also 22 (cm) distance
                stepper_2.run();
              }
            }
          }
        
          // Send confirmation to customer
          //client.println("movement performed");
          //Servo_Rotatif_1.detach();
          //Servo_Translatif_1.detach();
          //Servo_Rotatif_2.detach();
          //Servo_Translatif_2.detach();          
        }
      }
    }
  }
}
