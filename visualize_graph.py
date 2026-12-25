from pathlib import Path

from app.agent.graph import agent

# Get the visual structure of the compiled graph
graph = agent.get_graph()

# Generate PNG image
png_image = graph.draw_mermaid_png()

# Save the PNG in the project directory
output_path = Path("agentic_rag_graph.png")
output_path.write_bytes(png_image)

print(f"Graph successfully saved at: {output_path.resolve()}")