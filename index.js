import { ChatPromptTemplate } from "@langchain/core/prompts";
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

// const stream = await model.stream([
//   // {
//   //   role: "system",
//   //   content: "You are a helpful assistant that translates English to French.",
//   // },
//   {
//     role: "user",
//     content: "write a poem",
//   },
// ]);

// for await (const chunkMessage of stream) {
//   console.log(chunkMessage.content);
// }

// console.log({ res: res?.content });

const promptTemplate = ChatPromptTemplate.fromMessages([
  ["system", "Translate the following text into {language}."],
  ["user", "{text}"],
]);

// const promptValue = await promptTemplate.invoke({
//   language: "russian",
//   text: "hello",
// });


// console.log({ promptValue });


const chain = promptTemplate.pipe(model);

const response = await chain.invoke({
  language: "russian",
  text: "i love mangos",
});


console.log({ response: response?.content });