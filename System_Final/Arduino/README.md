# So in this is the code for the Arduino R4 Wifi. 

Most of it is a continuation from Florent's internship work. Most of it is translated to English, but not all but it should be understandable. 

## Uploading

- First of all, the correct board library should be installed. The board library should be findable by searching for Arduino Renesas UNO R4 Boards.
- After installation, you select the WIFI version of the board. 
- Then connect the Arduino with the accompanying cable to your laptop/pc. 
- Afterwards you select the COM port. 
- And finally you upload the code.

## Running

After uploading, as long as the Arduino is powered, it will run the main code loop after setup is completed. In this case the Arduino will first search for an internet connection to run the TCP on. 

In the Arduino code the wifi settings can be changed to connect to any wifi type. However, your host pc/laptop should also be able to find the Arduino over the wifi. How I did this:
- Start up hotspot on my laptop.
- Set the name and password to the settings in the Arduino code.
- Afterwards, connect. 
- After successful connection, the Arduino will continue to the main loop and give you the IP either visible in your hotspot settings, or visible in the debug serial monitor window.

## Debugging
If you keep the cable for uploading attached. You can select in the Arduino IDE the serial monitor tool. With this, you can see the debug messages from the Arduino. So select this tool and then reset the Arduino and you will see for example:

08:35:54.600 -> Inital stepper 1: 0
08:35:54.600 -> Inital stepper 2: 0
08:35:54.600 -> Trying to connect to the WiFi network...

This will give you the IP that is necessary for the Host pc/laptop code as well. 
Furthermore, it will give you insights in the control commands to the servo's and stepper motors. 

# Hardware 
Make sure the hardware is connected correctly.