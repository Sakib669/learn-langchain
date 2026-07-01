import { ChatGoogle } from "@langchain/google";
import "dotenv/config";

const model = new ChatGoogle({
  model: "gemini-2.5-flash",
  apiKey: process.env.GOOGLE_API_KEY,
});

const res = await model.invoke([
    {
      role: "system",
      content: "You are a helpful assistant that translates English to French.",
    },
    {
      role: "user",
      content: "What is the capital of France?",
    }
  ],);


console.log({ res }); 