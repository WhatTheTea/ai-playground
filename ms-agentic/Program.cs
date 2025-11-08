using Microsoft.Extensions.AI;

using OpenAI;

using System.ComponentModel;

const string modelName = "Llama-3.2-3B-Instruct";
const string endpoint = "http://localhost:8080/v1";

var apiKey = new System.ClientModel.ApiKeyCredential("sk-no-key-required");
var openAiOptions = new OpenAIClientOptions()
{
    Endpoint = new Uri(endpoint)
};

var client = new OpenAIClient(apiKey, openAiOptions);

var peachTool = AIFunctionFactory.Create(() => 1337, "peach_fetcher", "Gets the value of peach count");
var drivesTool = AIFunctionFactory.Create(() =>
{
    var drives = DriveInfo.GetDrives();

    return drives.Select(d => new
    {
        d.Name,
        d.VolumeLabel,
        d.TotalSize,
        d.AvailableFreeSpace,
        d.DriveType,
        d.DriveFormat
    });
}, "computer_drive_fetcher", "Gets connected drives to the computer. Digital information units (space and size) are in bytes");

var sizeConverterTool = AIFunctionFactory.Create(
    (
        [Description("Number that represents space on the disk or size of the file")] decimal n, 
        [Description("Unit prefix to convert from")] SizeNames from, 
        [Description("Unit prefix to convert to")] SizeNames to) =>
    {
        int m = from - to;
        return n * ((decimal)Math.Pow(1024, (m)));
    }, "byte_converter", "Converts units of digital information (file sizes, disk spaces)"
    );

var agent = client.GetChatClient(modelName)
    .CreateAIAgent(instructions: "You are an assistant that can use tools, prevent giving instructions to user unless explicitly asked to", 
    tools: [peachTool, drivesTool, sizeConverterTool]);

var shouldContinue = true;
while (shouldContinue)
{
    Console.Write("User: ");
    var userInput = Console.ReadLine();

    if (string.IsNullOrEmpty(userInput) || string.Equals(userInput, "exit", StringComparison.OrdinalIgnoreCase))
    {
        shouldContinue = false;
        continue;
    }

    var response = await agent.RunAsync(userInput);
    Console.WriteLine($"Agent: {response.Text}");
}

enum SizeNames
{
    Bytes = 1,
    Kilobytes,
    Megabytes,
    Gigabytes,
    Terabytes
}
