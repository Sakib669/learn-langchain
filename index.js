import { ChatGoogle } from "@langchain/google";
import "dotenv/config";

const model = new ChatGoogle({
  model: "gemini-2.5-flash",
  apiKey: process.env.GOOGLE_API_KEY,
  streaming: true,
  temperature: 0.3,
  maxToken: 80,
  maxRetries: 3,
});

const res = await model.invoke([
  {
    role: "system",
    content: "You are a helpful assistant that translates English to French.",
  },
  {
    role: "user",
    content: "What is the capital of France?",
  },
]);

const stream = await model.stream([
  // {
  //   role: "system",
  //   content: "You are a helpful assistant that translates English to French.",
  // },
  {
    role: "user",
    content: "write a poem",
  },
]);

for await (const chunkMessage of stream) {
  console.log(chunkMessage.content);
}

// console.log({ res: res?.content });
