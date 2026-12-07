import subprocess
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
NODES_FILE = SIM_DIR / "_temp_glosa.nod.xml"
EDGES_FILE = SIM_DIR / "_temp_glosa.edg.xml"
OUT_NET = SIM_DIR / "glosa_network.net.xml"

# 3 Signalized Junctions in a straight line (B1 -> C1 -> D1) + Return Loop
nodes_xml = """<?xml version="1.0" encoding="UTF-8"?>
<nodes>
    <node id="A1" x="0.0"   y="250.0" type="priority"/>
    <node id="B1" x="250.0" y="250.0" type="traffic_light"/>
    <node id="C1" x="500.0" y="250.0" type="traffic_light"/>
    <node id="D1" x="750.0" y="250.0" type="traffic_light"/>
    <node id="E1" x="950.0" y="250.0" type="priority"/>

    <!-- Return Loop Top Nodes -->
    <node id="E2" x="950.0" y="500.0" type="priority"/>
    <node id="A2" x="0.0"   y="500.0" type="priority"/>

    <!-- Cross-Streets at B1, C1, D1 -->
    <node id="B0" x="250.0" y="50.0"  type="priority"/>
    <node id="B2" x="250.0" y="450.0" type="priority"/>
    <node id="C0" x="500.0" y="50.0"  type="priority"/>
    <node id="C2" x="500.0" y="450.0" type="priority"/>
    <node id="D0" x="750.0" y="50.0"  type="priority"/>
    <node id="D2" x="750.0" y="450.0" type="priority"/>
</nodes>
"""

edges_xml = """<?xml version="1.0" encoding="UTF-8"?>
<edges>
    <!-- Main 3-Signal Corridor (A1 -> B1 -> C1 -> D1 -> E1) @ 10.0 m/s (36 km/h) -->
    <edge id="A1B1" from="A1" to="B1" numLanes="2" speed="10.0"/>
    <edge id="B1C1" from="B1" to="C1" numLanes="2" speed="10.0"/>
    <edge id="C1D1" from="C1" to="D1" numLanes="2" speed="10.0"/>
    <edge id="D1E1" from="D1" to="E1" numLanes="2" speed="10.0"/>

    <!-- Smooth Return Loop (E1 -> E2 -> A2 -> A1) -->
    <edge id="E1E2" from="E1" to="E2" numLanes="2" speed="10.0"/>
    <edge id="E2A2" from="E2" to="A2" numLanes="2" speed="10.0"/>
    <edge id="A2A1" from="A2" to="A1" numLanes="2" speed="10.0"/>

    <!-- Cross-Streets at B1, C1, D1 -->
    <edge id="B0B1" from="B0" to="B1" numLanes="1" speed="10.0"/>
    <edge id="B1B2" from="B1" to="B2" numLanes="1" speed="10.0"/>
    <edge id="C0C1" from="C0" to="C1" numLanes="1" speed="10.0"/>
    <edge id="C1C2" from="C1" to="C2" numLanes="1" speed="10.0"/>
    <edge id="D0D1" from="D0" to="D1" numLanes="1" speed="10.0"/>
    <edge id="D1D2" from="D1" to="D2" numLanes="1" speed="10.0"/>
</edges>
"""

NODES_FILE.write_text(nodes_xml.strip(), encoding="utf-8")
EDGES_FILE.write_text(edges_xml.strip(), encoding="utf-8")

cmd = [
    "netconvert",
    "--node-files", str(NODES_FILE),
    "--edge-files", str(EDGES_FILE),
    "--output-file", str(OUT_NET),
    "--tls.guess", "true",
    "--default.junctions.radius", "8"
]

subprocess.run(cmd, check=True)
NODES_FILE.unlink(missing_ok=True)
EDGES_FILE.unlink(missing_ok=True)
print("3-Signal Straight Corridor GLOSA Network Ready!")