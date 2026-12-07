# TravelBot: Intelligent Multi-Tool Agentic Travel Assistant

**TravelBot** is an experimental multi-tool AI travel assistant built with **LangGraph**, **LanceDB**, **LlamaParse**, and specialized APIs such as Amadeus and Tavily. It provides a range of travel-related capabilities, including searching for flights and hotels, finding restaurants, retrieving weather information through web search, performing currency conversions, searching travel FAQs, and generating customized travel itineraries.

---

## Table of Contents

1. [Project Architecture Overview](#project-architecture-overview)
2. [Section-by-Section Implementation Details](#section-by-section-implementation-details)
   * [Section 1: Environment Setup & API Configuration](#section-1-environment-setup--api-configuration)
   * [Section 2: Data Ingestion, Parsing & Normalization](#section-2-data-ingestion-parsing--normalization)
   * [Section 3: Vector Database Construction (LanceDB)](#section-3-vector-database-construction-lancedb)
   * [Section 4: Tool Definitions & Integrations](#section-4-tool-definitions--integrations)
   * [Section 5: Agent Architecture & State Orchestration (LangGraph)](#section-5-agent-architecture--state-orchestration-langgraph)
   * [Section 6: Interactive Terminal Interface (CLI)](#section-6-interactive-terminal-interface-cli)
3. [In-Depth Analysis of 14 Test Scenarios](#in-depth-analysis-of-14-test-scenarios)
4. [Tech Stack Summary](#tech-stack-summary)
5. [Installation & Setup Guide](#installation--setup-guide)
6. [Known Limitations](#known-limitations)

---

## Project Architecture Overview

The system processes incoming natural language queries through an agentic loop. Depending on user intent, **LangGraph** dynamically routes execution through custom Python tools or returns synthesized direct answers while maintaining conversational context across interactions.

```text
                    +---------------------------+
                    |        User Query         |
                    +-------------+-------------+
                                  |
                                  v
                    +---------------------------+
                    |    LangGraph Reasoner     |
                    |       (GPT-4o/3.5)        |
                    +-------------+-------------+
                                  |
            +---------------------+---------------------+
            |                     |                     |
            v                     v                     v
+-------------------+   +-------------------+   +-------------------+
| Vector Search DB  |   | External APIs     |   | Deterministic     |
| (LanceDB / BGE)   |   | (Amadeus, Tavily) |   | Calculators       |
+---------+---------+   +---------+---------+   +---------+---------+
          |                       |                       |
          +-----------------------+-----------------------+
                                  |
                                  v
                    +---------------------------+
                    |   Synthesizer & Response  |
                    +---------------------------+
```

---

## Section-by-Section Implementation Details

### Section 1: Environment Setup & API Configuration

* **Objective**: Establish secure environment management and load the required library dependencies.
* **Implementation**:
  * Uses `python-dotenv` to load sensitive API credentials (OpenAI, Amadeus, Tavily, and LlamaCloud) from environment variables.
  * Installs foundational libraries, including `langchain`, `langgraph`, `lancedb`, `llama-parse`, and `amadeus`.
  * Supports configuring API credentials through a `.env` file.

### Section 2: Data Ingestion, Parsing & Normalization

* **Objective**: Prepare structured and unstructured data sources for retrieval.
* **Implementation**:
  * Downloads IATA airport code datasets and currency mapping tables from Kaggle.
  * Employs **LlamaParse** to convert PDF handbooks into structured Markdown documents while preserving headers and page metadata.
  * Implements fuzzy string matching using Python's standard `difflib` library to identify and correct misspelled city or airport names against official IATA datasets.

### Section 3: Vector Database Construction (LanceDB)

* **Objective**: Create a high-performance vector store for semantic document search.
* **Implementation**:
  * Defines Pydantic data models (`FAQSchema` and `BookSchema`) extending `lancedb.pydantic.LanceModel`.
  * Integrates HuggingFace's `BAAI/bge-small-en-v1.5` text-embedding model directly into the LanceDB schema registry.
  * Ingests parsed handbook Markdown chunks into LanceDB tables for semantic dense vector search.

### Section 4: Tool Definitions & Integrations

* **Objective**: Equip the LLM agent with specialized execution tools annotated with `@tool`.

* **Implementation**:
  * `search_flights`: Connects to the Amadeus Flight Offers Search API with dynamic city-to-IATA code translation.
  * `search_hotels`: Queries the Amadeus Hotel Search API and uses Tavily Web Search as a supplementary source when the primary API does not provide sufficient results.
  * `search_restaurants`: Uses Tavily API to retrieve web search results about local dining options, restaurant ratings, and culinary specialties. The freshness of the results depends on the underlying sources.
  * `get_weather_info`: Retrieves weather-related information through Tavily Search API. The reliability and freshness of the information depend on the retrieved web sources.
  * `get_currency_info`: Computes conversions between global currencies using exchange-rate information available to the tool. The source and freshness of the exchange-rate data should be considered when interpreting results.
  * `search_faq`: Executes similarity queries against the LanceDB FAQ table to retrieve relevant travel-related information.
  * `plan_trip`: Synthesizes multi-day travel schedules using date interval calculations and relevant vector context.

### Section 5: Agent Architecture & State Orchestration (LangGraph)

* **Objective**: Construct a state-driven computational graph to handle tool selection, conversational memory, and execution branching.

* **Implementation**:
  * Sets up a `StateGraph` containing a central `reasoner_node` bound to all 7 tools.
  * Uses `tools_condition` to dynamically route control between tool calls and final user outputs.
  * Integrates thread checkpointers to preserve conversational context across multiple turns within the same conversation thread.

### Section 6: Interactive Terminal Interface (CLI)

* **Objective**: Provide a user-friendly command-line environment for interacting with TravelBot.

* **Implementation**:
  * Implements `chat_cli()`, a REPL loop handling session IDs, input processing, and streaming response delivery.
  * Supports interactive system commands such as `exit` and `clear`.

---

## In-Depth Analysis of 14 Test Scenarios

The following scenarios describe the main test cases documented for evaluating TravelBot. They cover individual tools, multi-tool execution, conversational memory, error handling, and end-to-end travel planning.

### Test 1: Direct Flight Search

* **Query**: "Find flights from Tehran to Dubai on May 10, 2027."
* **Tool Invoked**: `search_flights`
* **Result**: The agent maps "Tehran" to `IKA` and "Dubai" to `DXB`, queries the Amadeus API, and returns available flight options with pricing and departure times, depending on the API environment and available offers.
* **Analysis**: Demonstrates entity recognition and automatic city-to-IATA translation without requiring the user to provide raw airport codes.

### Test 2: Hotel Search with Automatic Fallback

* **Query**: "Find available hotels in Paris from June 15, 2027 to June 19, 2027."
* **Tool Invoked**: `search_hotels` (Amadeus API → Tavily Web Search Fallback)
* **Result**: When the Amadeus API does not provide sufficient results for the requested period, the tool can use Tavily Web Search to retrieve additional information about hotels in Paris.
* **Analysis**: Demonstrates the fallback mechanism for situations involving limited results from the primary search provider. Web search results should not be interpreted as confirmed room availability or completed hotel reservations.

### Test 3: Local Restaurant Discovery

* **Query**: "What are the best Italian restaurants in Rome?"
* **Tool Invoked**: `search_restaurants`
* **Result**: Tavily API retrieves web search results about popular restaurants in Rome, including cuisine specialties and available address details.
* **Analysis**: Demonstrates the use of web search for retrieving information about local dining options and recommendations. The freshness of the results depends on the retrieved sources.

### Test 4: Weather Information Retrieval

* **Query**: "Check current weather and forecast for Tokyo."
* **Tool Invoked**: `get_weather_info`
* **Result**: The tool retrieves weather-related information, including available temperature readings, precipitation information, and general weather forecasts from web sources.
* **Analysis**: Demonstrates the agent's ability to retrieve environmental information relevant to travel planning. Since the information is obtained through web search, its publication time and source should be considered.

### Test 5: Financial Currency Conversion

* **Query**: "Convert 500 USD to EUR and show the exchange rate."
* **Tool Invoked**: `get_currency_info`
* **Result**: The tool calculates the conversion value using the exchange-rate information available to it and provides the corresponding exchange-rate context.
* **Analysis**: Demonstrates numerical currency conversion through a dedicated tool rather than relying solely on an LLM-generated estimate. The reliability of the result depends on the accuracy and freshness of the underlying exchange-rate data.

### Test 6: Semantic Handbook FAQ Search

* **Query**: "What are the visa rules and baggage allowance policies?"
* **Tool Invoked**: `search_faq`
* **Result**: The query is embedded using `BAAI/bge-small-en-v1.5` and matched against vector records in LanceDB, returning relevant passages from the indexed handbook documents.
* **Analysis**: Demonstrates semantic vector search and retrieval-augmented question answering based on the available source documentation.

### Test 7: Structured Multi-Day Itinerary Generation

* **Query**: "Plan a 4-day trip to Istanbul focused on historical landmarks."
* **Tool Invoked**: `plan_trip`
* **Result**: The agent generates a day-by-day itinerary, organizing historical attractions into morning, afternoon, and evening activities.
* **Analysis**: Demonstrates structured travel itinerary generation by combining relevant context with logical time allocation across multiple days.

### Test 8: Multi-Tool Chained Execution Workflow

* **Query**: "I want to visit Barcelona from London next month. Search flights, suggest hotels, and give me the weather forecast."
* **Tools Invoked**: `search_flights`, `search_hotels`, `get_weather_info`
* **Result**: The agent processes the multi-part request, invokes the relevant tools, and combines their outputs into a single response covering flights, hotel information, and weather.
* **Analysis**: Validates LangGraph's ability to coordinate multiple tool calls and combine their results within a single travel-planning workflow.

### Test 9: Typographical Error Correction & Fuzzy Matching

* **Query**: "Find flights from 'Teheran' to 'Instanbul'."
* **Tools Invoked**: Data Normalization Pipeline + `search_flights`
* **Result**: The fuzzy matching mechanism implemented with `difflib` identifies the misspelled city names and maps them to the corresponding normalized names and airport codes: "Tehran" (`IKA`) and "Istanbul" (`IST`).
* **Analysis**: Demonstrates fuzzy string matching and entity normalization, allowing the system to handle common typographical errors in user queries.

### Test 10: Out-of-Domain Query Handling

* **Query**: "How do I book a ticket to Mars on a space shuttle?"
* **Tools Invoked**: `search_faq` / Reasoning Node Guardrails
* **Result**: When the query does not match relevant information in the available knowledge base, the agent can identify that the request falls outside the supported travel services and respond accordingly.
* **Analysis**: Demonstrates out-of-domain query handling and the system's ability to avoid presenting unsupported services as available capabilities.

### Test 11: Conversational Memory & Multi-turn Dialogue

* **User Turn 1**: "Find flights from Tehran to Munich from March 10 to March 17, 2027."
* **User Turn 2**: "What is the weather like there during that week?"
* **Tools Invoked**: Thread Memory Checkpointer + `get_weather_info`
* **Result**: The agent uses the previous conversation context to identify that "there" refers to Munich and that "that week" refers to March 10–17, 2027. It then retrieves the relevant weather information without requiring the user to repeat the destination and travel dates.
* **Analysis**: Demonstrates conversational state retention and context propagation across multiple turns. Both the destination and the requested time interval are established in the first turn.

### Test 12: API Rate-Limit Handling & Graceful Degradation

* **Query**: Repeated flight and hotel search requests that may trigger API rate limits.
* **Tools Invoked**: System Exception Wrappers
* **Result**: The tool wrappers handle API exceptions, such as HTTP 429 rate-limit responses, and return appropriate error or fallback messages instead of terminating the CLI application.
* **Analysis**: Demonstrates exception handling and graceful degradation when external services impose request limits or become temporarily unavailable. This behavior should be verified using controlled API responses or mocked exceptions, rather than relying exclusively on successful requests.

### Test 13: Constraint-Based Budget Planning

* **Query**: "Create a 3-day low-budget itinerary for Prague."
* **Tools Invoked**: `plan_trip`, `search_restaurants`
* **Result**: The generated itinerary prioritizes free cultural attractions, public transportation guidance, and affordable local dining recommendations.
* **Analysis**: Demonstrates the agent's ability to incorporate qualitative user constraints, such as budget preferences, into its travel recommendations and itinerary generation.

### Test 14: Comprehensive End-to-End Travel Package Assembly

* **Query**: "Organize a complete 7-day trip to Tokyo including flights, hotels, dining, current weather, currency conversion, visa and baggage-policy information, and a daily itinerary."
* **Tools Expected**: `search_flights`, `search_hotels`, `search_restaurants`, `get_weather_info`, `get_currency_info`, `search_faq`, `plan_trip`
* **Result**: The agent processes the user's comprehensive travel request and coordinates the relevant tools to produce a unified travel-planning response covering flights, hotel information, dining recommendations, weather, currency conversion, travel FAQ information, and a day-by-day itinerary.
* **Analysis**: Represents an end-to-end evaluation of the agentic framework, testing its ability to interpret a complex travel request, select relevant tools, coordinate their execution, and synthesize the retrieved information into a structured response. Actual tool invocations should be verified through the execution trace.


### Test 15: Multi-Tool Travel Planning for London

* **Query**: "I'm traveling to London next week. First, check the weather, then find hotels near central London, and suggest some restaurants."
* **Tools Invoked**: `get_weather_info`, `hotel_search`, `restaurant_search`
* **Result**: The agent successfully invokes all three tools and combines their results into a single travel-planning response.
  * **Weather Information**: Retrieves a weather forecast for London, including a temperature of 8.3°C, light rain, 87% humidity, and wind speed of 16.6 km/h.
  * **Hotel Search**: Uses the hotel search tool to retrieve accommodation information. The execution output suggests Holiday Inn Express Hemel Hempstead with a reported price of £503.00.
  * **Restaurant Search**: Retrieves web search results containing restaurant recommendations and dining guides for London.
* **Analysis**: Demonstrates LangGraph's ability to coordinate multiple independent tools in response to a single natural language request. It also evaluates the agent's ability to combine weather, accommodation, and restaurant information into a coherent travel-planning response. The retrieved hotel location and restaurant search results should be checked for geographical relevance, as the recorded execution includes a hotel outside central London and at least one result referring to London, Ontario.

### Test 16: Integrated Flight Search, Currency Conversion & Itinerary Planning

* **Query**: "I need to fly from Dubai to Singapore on March 10th. Also check the currency exchange rate and plan a 4-day itinerary."
* **Tools Invoked**: `flight_search`, `get_currency_info`, `trip_planning`
* **Result**: The agent invokes all three tools and attempts to assemble a comprehensive travel response.
  * **Flight Search**: Retrieves three flight options from Dubai to Singapore for March 10, 2026, including airline information, departure times, flight durations, stop counts, and prices.
  * **Currency Conversion**: Invokes the currency information tool to retrieve the exchange rate between the United Arab Emirates and Singapore. However, the tool fails to retrieve the requested exchange-rate information in the recorded execution.
  * **Trip Planning**: Generates a four-day itinerary for Singapore, covering attractions and activities such as Clarke Quay, the National Museum of Singapore, Little India, Gardens by the Bay, Orchard Road, and Singapore Botanic Gardens.
* **Analysis**: Demonstrates the agent's ability to orchestrate multiple specialized tools for a comprehensive international travel request. It evaluates the integration of flight search, currency information retrieval, and multi-day itinerary generation within a single workflow. It also highlights the importance of graceful handling of partial tool failures, since the currency conversion request was unsuccessful while the other two tools returned results.

---

## Tech Stack Summary

| Domain | Technology |
| --- | --- |
| **Agent Framework** | LangChain / LangGraph |
| **LLM Engine** | OpenAI GPT-4o / GPT-3.5-Turbo |
| **LLM Integrations** | LangChain OpenAI and Google GenAI integrations |
| **Vector Database** | LanceDB |
| **Embedding Model** | HuggingFace (`BAAI/bge-small-en-v1.5`) |
| **PDF Processing** | LlamaParse (LlamaIndex) |
| **External APIs** | Amadeus API (Flights/Hotels), Tavily API (Web Search) |
| **Data Processing** | Pandas, Pydantic, Difflib, Python-Dotenv |

---

## Installation & Setup Guide

### 1. Clone the Repository

The AI-Travel-Assistant project is located inside the Natural-Language-Processing repository.

```bash
git clone https://github.com/hrnm2003/Natural-Language-Processing.git

cd Natural-Language-Processing/AI-Travel-Assistant
```

### 2. Configure Environment Variables

Create a `.env` file in the `AI-Travel-Assistant` directory:

```env
OPENAI_API_KEY=your_openai_api_key

AMADEUS_CLIENT_ID=your_amadeus_client_id
AMADEUS_CLIENT_SECRET=your_amadeus_client_secret

TAVILY_API_KEY=your_tavily_api_key

LLAMA_CLOUD_API_KEY=your_llama_cloud_api_key
```

Replace the example values with your actual API credentials.

**Important:** Never commit your `.env` file or expose your API keys in public repositories.

### 3. Install Dependencies

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS and Linux:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

The current `requirements.txt` does not include Jupyter Notebook. Therefore, install the Notebook environment separately:

```bash
pip install notebook ipykernel
```

**Note:** The current requirements file does not pin package versions or explicitly declare a minimum supported Python version. For reproducible installations, use a Python environment that has been tested with the project's dependencies and consider pinning the dependency versions.

### 4. Run the Project

Launch the interactive Jupyter Notebook:

```bash
jupyter notebook travel_bot.ipynb
```

Open `travel_bot.ipynb` and execute the notebook cells in their appropriate order.

After the required functions and tools have been initialized, the interactive command-line interface can be started by executing:

```python
chat_cli()
```

---

## Known Limitations

* **Hotel Search vs. Booking:** The `search_hotels` tool retrieves hotel information and search results. Searching for a hotel does not necessarily mean that a room has been booked or that availability has been confirmed.
* **Weather Information:** Weather-related information is retrieved through Tavily Web Search. Results may not be as accurate or up-to-date as data obtained directly from a dedicated meteorological service.
* **Currency Exchange Rates:** Currency conversion accuracy depends on the underlying exchange-rate data. The data source and retrieval timestamp should be checked when interpreting exchange-rate results.
* **External API Dependencies:** Flight and hotel searches depend on the availability, configuration, and usage limits of the Amadeus API. Web search functionality similarly depends on the availability of Tavily.
* **Knowledge Base Coverage:** The `search_faq` tool can retrieve information only from documents that have been successfully processed and indexed in LanceDB. Information absent from the indexed documents may not be available.
* **Semantic Search Limitations:** Similarity-based retrieval does not guarantee that every retrieved passage is fully relevant or sufficient to answer a user's question.
* **Conversational Context:** Multi-turn memory depends on the LangGraph thread and checkpointer configuration. Context preservation should be evaluated within the configured conversation scope.
* **API Rate Limits and Failures:** External services may impose request limits or experience temporary outages. The system's ability to handle these situations depends on the implemented exception-handling and fallback mechanisms.

</markdown>
