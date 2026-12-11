// Gemini API Chatbot in Node.js
// This script allows you to chat with Google's Gemini model from the command line.
// The API key is read from the GEMINI_API_KEY environment variable, or from a
// .env file next to this script (loaded by dotenv).
// Never paste a real key into this file: it would end up in git history.

import 'dotenv/config'; // Loads GEMINI_API_KEY from .env if present
import readlineSync from 'readline-sync'; // For command-line input
import { GoogleGenAI } from '@google/genai'; // Official Gemini API Node.js SDK

// Set GEMINI_API_KEY in your shell before running, e.g. export GEMINI_API_KEY=...
const API_KEY = process.env.GEMINI_API_KEY || "YOUR_GEMINI_API_KEY";

// Initialize the Gemini API client
const ai = new GoogleGenAI({ apiKey: API_KEY });

console.log("Gemini Chatbot (type 'exit' to quit)");

// Main chat loop
async function chat() {
  while (true) {
    const userInput = readlineSync.question('You: '); // Get user input
    if (userInput.toLowerCase() === 'exit') break; // Exit condition
    // Send the user input to Gemini and get the response
    const response = await ai.models.generateContent({
      model: "gemini-2.5-flash", // Use the high-throughput Gemini model
      contents: userInput
    });
    console.log('Gemini:', response.text); // Print Gemini's response
  }
}

chat();