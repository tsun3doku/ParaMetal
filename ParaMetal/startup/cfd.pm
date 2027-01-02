{
  "app": "ParaMetal",
  "graph": {
    "edges": [
      {
        "fromNode": 1,
        "fromSocket": 1,
        "id": 1,
        "toNode": 3,
        "toSocket": 3
      },
      {
        "fromNode": 3,
        "fromSocket": 4,
        "id": 2,
        "toNode": 5,
        "toSocket": 7
      },
      {
        "fromNode": 5,
        "fromSocket": 8,
        "id": 7,
        "toNode": 14,
        "toSocket": 24
      },
      {
        "fromNode": 9,
        "fromSocket": 15,
        "id": 13,
        "toNode": 10,
        "toSocket": 16
      },
      {
        "fromNode": 5,
        "fromSocket": 8,
        "id": 14,
        "toNode": 11,
        "toSocket": 18
      },
      {
        "fromNode": 10,
        "fromSocket": 17,
        "id": 16,
        "toNode": 13,
        "toSocket": 22
      },
      {
        "fromNode": 11,
        "fromSocket": 19,
        "id": 17,
        "toNode": 13,
        "toSocket": 22
      },
      {
        "fromNode": 13,
        "fromSocket": 23,
        "id": 19,
        "toNode": 14,
        "toSocket": 25
      },
      {
        "fromNode": 15,
        "fromSocket": 27,
        "id": 21,
        "toNode": 18,
        "toSocket": 36
      },
      {
        "fromNode": 14,
        "fromSocket": 26,
        "id": 22,
        "toNode": 18,
        "toSocket": 35
      },
      {
        "fromNode": 22,
        "fromSocket": 47,
        "id": 25,
        "toNode": 14,
        "toSocket": 40
      },
      {
        "fromNode": 22,
        "fromSocket": 47,
        "id": 26,
        "toNode": 20,
        "toSocket": 41
      },
      {
        "fromNode": 20,
        "fromSocket": 42,
        "id": 27,
        "toNode": 21,
        "toSocket": 43
      },
      {
        "fromNode": 26,
        "fromSocket": 57,
        "id": 28,
        "toNode": 18,
        "toSocket": 37
      },
      {
        "fromNode": 19,
        "fromSocket": 39,
        "id": 29,
        "toNode": 22,
        "toSocket": 46
      },
      {
        "fromNode": 22,
        "fromSocket": 47,
        "id": 30,
        "toNode": 23,
        "toSocket": 48
      },
      {
        "fromNode": 23,
        "fromSocket": 49,
        "id": 31,
        "toNode": 25,
        "toSocket": 52
      },
      {
        "fromNode": 21,
        "fromSocket": 45,
        "id": 32,
        "toNode": 25,
        "toSocket": 53
      },
      {
        "fromNode": 22,
        "fromSocket": 47,
        "id": 33,
        "toNode": 24,
        "toSocket": 50
      },
      {
        "fromNode": 24,
        "fromSocket": 51,
        "id": 34,
        "toNode": 26,
        "toSocket": 55
      },
      {
        "fromNode": 25,
        "fromSocket": 54,
        "id": 35,
        "toNode": 26,
        "toSocket": 56
      }
    ],
    "nextEdgeId": 36,
    "nextNodeId": 27,
    "nextSocketId": 58,
    "nodes": [
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 1,
        "inputs": [],
        "outputs": [
          {
            "contract": {
              "producedPayloadType": 1
            },
            "direction": "Output",
            "id": 1,
            "name": "Mesh",
            "required": true,
            "valueType": "Mesh",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "id": 1,
            "stringValue": "../models/cylinder.obj",
            "type": "String"
          },
          {
            "enumValue": "Meters",
            "id": 2,
            "intValue": 0,
            "type": "Enum"
          }
        ],
        "title": "Receiver Model",
        "typeId": "model",
        "x": -100,
        "y": 80
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 3,
        "inputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Points"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 3,
            "name": "Geometry",
            "required": false,
            "valueType": "None",
            "variadic": false
          }
        ],
        "outputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Points"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Output",
            "id": 4,
            "name": "Geometry",
            "required": true,
            "valueType": "None",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "floatValue": 0,
            "id": 1,
            "type": "Float"
          },
          {
            "floatValue": 0.025,
            "id": 2,
            "type": "Float"
          },
          {
            "floatValue": -0.08,
            "id": 3,
            "type": "Float"
          },
          {
            "floatValue": 0,
            "id": 4,
            "type": "Float"
          },
          {
            "floatValue": 90,
            "id": 5,
            "type": "Float"
          },
          {
            "floatValue": 0,
            "id": 6,
            "type": "Float"
          },
          {
            "floatValue": 1,
            "id": 7,
            "type": "Float"
          },
          {
            "floatValue": 1,
            "id": 8,
            "type": "Float"
          },
          {
            "floatValue": 1,
            "id": 9,
            "type": "Float"
          }
        ],
        "title": "Receiver Transform",
        "typeId": "transform",
        "x": -100,
        "y": 160
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 5,
        "inputs": [
          {
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 7,
            "name": "Mesh",
            "required": true,
            "valueType": "Mesh",
            "variadic": false
          }
        ],
        "outputs": [
          {
            "contract": {
              "producedPayloadType": 3
            },
            "direction": "Output",
            "id": 8,
            "name": "Remesh",
            "required": true,
            "valueType": "Remesh",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "id": 1,
            "intValue": 4,
            "type": "Int"
          },
          {
            "floatValue": 15,
            "id": 2,
            "type": "Float"
          },
          {
            "floatValue": 0.004,
            "id": 3,
            "type": "Float"
          },
          {
            "floatValue": 0.25,
            "id": 4,
            "type": "Float"
          },
          {
            "boolValue": false,
            "id": 5,
            "type": "Bool"
          },
          {
            "boolValue": false,
            "id": 7,
            "type": "Bool"
          },
          {
            "boolValue": false,
            "id": 8,
            "type": "Bool"
          },
          {
            "floatValue": 0.05,
            "id": 9,
            "type": "Float"
          }
        ],
        "title": "Receiver Remesh",
        "typeId": "remesh",
        "x": -100,
        "y": 240
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 9,
        "inputs": [],
        "outputs": [
          {
            "contract": {
              "producedPayloadType": 8
            },
            "direction": "Output",
            "id": 15,
            "name": "Points",
            "required": true,
            "valueType": "Points",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "id": 1,
            "intValue": 120000,
            "type": "Int"
          },
          {
            "floatValue": 0.12,
            "id": 2,
            "type": "Float"
          },
          {
            "floatValue": 0.041,
            "id": 3,
            "type": "Float"
          },
          {
            "floatValue": 0.22,
            "id": 4,
            "type": "Float"
          },
          {
            "enumValue": "Blue Noise",
            "id": 5,
            "intValue": 1,
            "type": "Enum"
          },
          {
            "id": 6,
            "intValue": 1,
            "type": "Int"
          }
        ],
        "title": "Points",
        "typeId": "points",
        "x": -200,
        "y": 80
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 10,
        "inputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Points"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 16,
            "name": "Geometry",
            "required": false,
            "valueType": "None",
            "variadic": false
          }
        ],
        "outputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Points"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Output",
            "id": 17,
            "name": "Geometry",
            "required": true,
            "valueType": "None",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "floatValue": 0,
            "id": 1,
            "type": "Float"
          },
          {
            "floatValue": 0.025,
            "id": 2,
            "type": "Float"
          },
          {
            "floatValue": 0,
            "id": 3,
            "type": "Float"
          },
          {
            "floatValue": 0,
            "id": 4,
            "type": "Float"
          },
          {
            "floatValue": 0,
            "id": 5,
            "type": "Float"
          },
          {
            "floatValue": 0,
            "id": 6,
            "type": "Float"
          },
          {
            "floatValue": 1,
            "id": 7,
            "type": "Float"
          },
          {
            "floatValue": 1,
            "id": 8,
            "type": "Float"
          },
          {
            "floatValue": 1,
            "id": 9,
            "type": "Float"
          }
        ],
        "title": "Points Transform",
        "typeId": "transform",
        "x": -200,
        "y": 160
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 11,
        "inputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Remesh"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 18,
            "name": "Geometry",
            "required": true,
            "valueType": "None",
            "variadic": false
          }
        ],
        "outputs": [
          {
            "contract": {
              "producedPayloadType": 8
            },
            "direction": "Output",
            "id": 19,
            "name": "Points",
            "required": true,
            "valueType": "Points",
            "variadic": false
          }
        ],
        "parameters": [],
        "title": "Mesh Points",
        "typeId": "mesh_points",
        "x": -200,
        "y": 240
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 13,
        "inputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Points"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 22,
            "name": "Geometry",
            "required": true,
            "valueType": "None",
            "variadic": true
          }
        ],
        "outputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Points"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Output",
            "id": 23,
            "name": "Geometry",
            "required": true,
            "valueType": "None",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "floatValue": 0.001500000013038516,
            "id": 1,
            "type": "Float"
          }
        ],
        "title": "Merge",
        "typeId": "merge",
        "x": 0,
        "y": 320
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 14,
        "inputs": [
          {
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 24,
            "name": "Remeshes",
            "required": false,
            "valueType": "Remesh",
            "variadic": true
          },
          {
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 25,
            "name": "Points",
            "required": true,
            "valueType": "Points",
            "variadic": false
          },
          {
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 40,
            "name": "Domain",
            "required": true,
            "valueType": "None",
            "variadic": false,
            "acceptedValueTypes": [
              "Mesh",
              "Remesh"
            ]
          }
        ],
        "outputs": [
          {
            "contract": {
              "producedPayloadType": 7
            },
            "direction": "Output",
            "id": 26,
            "name": "Volume",
            "required": true,
            "valueType": "Volume",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "id": 2,
            "intValue": 128,
            "type": "Int"
          },
          {
            "floatValue": 0.01,
            "id": 5,
            "type": "Float"
          },
          {
            "floatValue": 0.0020000000949949026,
            "id": 6,
            "type": "Float"
          },
          {
            "id": 7,
            "intValue": 1,
            "type": "Int"
          },
          {
            "floatValue": 9.999999747378752e-05,
            "id": 9,
            "type": "Float"
          },
          {
            "floatValue": 0.75,
            "id": 10,
            "type": "Float"
          },
          {
            "boolValue": false,
            "id": 3,
            "type": "Bool"
          },
          {
            "boolValue": false,
            "id": 4,
            "type": "Bool"
          }
        ],
        "title": "Voronoi",
        "typeId": "voronoi",
        "x": 0,
        "y": 400
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 15,
        "inputs": [],
        "outputs": [
          {
            "contract": {
              "producedPayloadType": 5
            },
            "direction": "Output",
            "id": 27,
            "name": "Fluid",
            "required": true,
            "valueType": "Fluid",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "floatValue": 1.225,
            "id": 1,
            "type": "Float"
          },
          {
            "floatValue": 1005,
            "id": 2,
            "type": "Float"
          },
          {
            "floatValue": 0.026,
            "id": 3,
            "type": "Float"
          },
          {
            "floatValue": 20,
            "id": 4,
            "type": "Float"
          },
          {
            "floatValue": 1.516e-05,
            "id": 9,
            "type": "Float"
          }
        ],
        "title": "Fluid",
        "typeId": "fluid",
        "x": 100,
        "y": 400
      },
      {
        "flags": {
          "displayEnabled": true,
          "frozen": false
        },
        "id": 18,
        "inputs": [
          {
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 35,
            "name": "Volume",
            "required": true,
            "valueType": "Volume",
            "variadic": false
          },
          {
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 36,
            "name": "Fluid",
            "required": false,
            "valueType": "Fluid",
            "variadic": false
          },
          {
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 37,
            "name": "Boundary",
            "required": true,
            "valueType": "Boundary",
            "variadic": false
          }
        ],
        "outputs": [
          {
            "contract": {
              "producedPayloadType": 10
            },
            "direction": "Output",
            "id": 38,
            "name": "CFD",
            "required": true,
            "valueType": "Simulation",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "boolValue": true,
            "id": 1,
            "type": "Bool"
          },
          {
            "floatValue": 0.5,
            "id": 2,
            "type": "Float"
          },
          {
            "floatValue": 0.016666666666666666,
            "id": 3,
            "type": "Float"
          },
          {
            "floatValue": 0,
            "id": 4,
            "type": "Float"
          },
          {
            "floatValue": 0,
            "id": 5,
            "type": "Float"
          },
          {
            "floatValue": 0,
            "id": 6,
            "type": "Float"
          },
          {
            "id": 7,
            "intValue": 200,
            "type": "Int"
          },
          {
            "floatValue": 3e-05,
            "id": 8,
            "type": "Float"
          },
          {
            "floatValue": 10,
            "id": 9,
            "type": "Float"
          },
          {
            "enumValue": "SSPRK43",
            "id": 36,
            "intValue": 2,
            "type": "Enum"
          },
          {
            "enumValue": "CTENOZ3",
            "id": 37,
            "intValue": 1,
            "type": "Enum"
          },
          {
            "boolValue": false,
            "id": 28,
            "type": "Bool"
          },
          {
            "boolValue": true,
            "id": 29,
            "type": "Bool"
          },
          {
            "boolValue": true,
            "id": 30,
            "type": "Bool"
          },
          {
            "enumValue": "X",
            "id": 31,
            "intValue": 0,
            "type": "Enum"
          },
          {
            "floatValue": 0.5,
            "id": 32,
            "type": "Float"
          },
          {
            "boolValue": false,
            "id": 35,
            "type": "Bool"
          },
          {
            "boolValue": false,
            "id": 38,
            "type": "Bool"
          },
          {
            "enumValue": "Central",
            "id": 39,
            "intValue": 1,
            "type": "Enum"
          }
        ],
        "title": "Superfluid",
        "typeId": "cfd",
        "x": 40,
        "y": 480
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 19,
        "inputs": [],
        "outputs": [
          {
            "contract": {
              "producedPayloadType": 1
            },
            "direction": "Output",
            "id": 39,
            "name": "Mesh",
            "required": true,
            "valueType": "Mesh",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "id": 1,
            "type": "Float",
            "floatValue": 0.12
          },
          {
            "id": 2,
            "type": "Float",
            "floatValue": 0.04
          },
          {
            "id": 3,
            "type": "Float",
            "floatValue": 0.22
          }
        ],
        "title": "Simulation Domain",
        "typeId": "box",
        "x": 140,
        "y": 80
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 20,
        "inputs": [
          {
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 41,
            "name": "Mesh",
            "required": true,
            "valueType": "None",
            "variadic": false,
            "acceptedValueTypes": [
              "Mesh",
              "Remesh"
            ]
          }
        ],
        "outputs": [
          {
            "contract": {
              "producedPayloadType": 2
            },
            "direction": "Output",
            "id": 42,
            "name": "Mesh",
            "required": true,
            "valueType": "None",
            "variadic": false,
            "acceptedValueTypes": [
              "Mesh",
              "Remesh"
            ]
          }
        ],
        "parameters": [
          {
            "id": 2,
            "type": "Enum",
            "enumValue": "Face",
            "intValue": 2
          },
          {
            "id": 3,
            "type": "String",
            "stringValue": "Domain Faces"
          },
          {
            "id": 4,
            "type": "Enum",
            "enumValue": "Union",
            "intValue": 1
          },
          {
            "id": 6,
            "type": "String",
            "stringValue": ""
          },
          {
            "id": 7,
            "type": "String",
            "stringValue": ""
          },
          {
            "id": 8,
            "type": "Bool",
            "boolValue": true
          }
        ],
        "title": "Simulation Domain Faces",
        "typeId": "group",
        "x": 260,
        "y": 160
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 21,
        "inputs": [
          {
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 43,
            "name": "Group",
            "required": true,
            "valueType": "None",
            "variadic": false,
            "acceptedValueTypes": [
              "Mesh",
              "Remesh"
            ]
          },
          {
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 44,
            "name": "Boundary",
            "required": false,
            "valueType": "Boundary",
            "variadic": false
          }
        ],
        "outputs": [
          {
            "contract": {
              "producedPayloadType": 12
            },
            "direction": "Output",
            "id": 45,
            "name": "Boundary",
            "required": true,
            "valueType": "Boundary",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "id": 1,
            "type": "Enum",
            "enumValue": "No-Slip Wall",
            "intValue": 0
          },
          {
            "id": 2,
            "type": "Float",
            "floatValue": 0.0
          },
          {
            "id": 3,
            "type": "Float",
            "floatValue": 0.0
          },
          {
            "id": 4,
            "type": "Float",
            "floatValue": 0.0
          },
          {
            "id": 5,
            "type": "Enum",
            "enumValue": "Adiabatic",
            "intValue": 0
          },
          {
            "id": 6,
            "type": "Float",
            "floatValue": 5.0
          },
          {
            "id": 7,
            "type": "Float",
            "floatValue": 0.0
          },
          {
            "id": 8,
            "type": "Float",
            "floatValue": 0.0
          },
          {
            "id": 9,
            "type": "Float",
            "floatValue": 20.0
          }
        ],
        "title": "Boundary Conditions",
        "typeId": "boundary_conditions",
        "x": 260,
        "y": 240
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 23,
        "inputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Remesh"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 48,
            "name": "Mesh",
            "required": true,
            "valueType": "None",
            "variadic": false
          }
        ],
        "outputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Remesh"
            ],
            "contract": {
              "producedPayloadType": 2
            },
            "direction": "Output",
            "id": 49,
            "name": "Mesh",
            "required": true,
            "valueType": "None",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "enumValue": "Face",
            "id": 2,
            "intValue": 2,
            "type": "Enum"
          },
          {
            "id": 3,
            "stringValue": "Inlet Face",
            "type": "String"
          },
          {
            "enumValue": "Replace",
            "id": 4,
            "intValue": 0,
            "type": "Enum"
          },
          {
            "id": 6,
            "stringValue": "v1|type=2|count=2|2-3",
            "type": "String"
          },
          {
            "id": 7,
            "stringValue": "geometry:5574651935868768527",
            "type": "String"
          },
          {
            "boolValue": false,
            "id": 8,
            "type": "Bool"
          }
        ],
        "title": "Inlet Face",
        "typeId": "group",
        "x": 140,
        "y": 240
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 24,
        "inputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Remesh"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 50,
            "name": "Mesh",
            "required": true,
            "valueType": "None",
            "variadic": false
          }
        ],
        "outputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Remesh"
            ],
            "contract": {
              "producedPayloadType": 2
            },
            "direction": "Output",
            "id": 51,
            "name": "Mesh",
            "required": true,
            "valueType": "None",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "enumValue": "Face",
            "id": 2,
            "intValue": 2,
            "type": "Enum"
          },
          {
            "id": 3,
            "stringValue": "Outlet Face",
            "type": "String"
          },
          {
            "enumValue": "Replace",
            "id": 4,
            "intValue": 0,
            "type": "Enum"
          },
          {
            "id": 6,
            "stringValue": "v1|type=2|count=2|0-1",
            "type": "String"
          },
          {
            "id": 7,
            "stringValue": "geometry:5574651935868768527",
            "type": "String"
          },
          {
            "boolValue": false,
            "id": 8,
            "type": "Bool"
          }
        ],
        "title": "Outlet Face",
        "typeId": "group",
        "x": 140,
        "y": 320
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 25,
        "inputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Remesh"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 52,
            "name": "Group",
            "required": true,
            "valueType": "None",
            "variadic": false
          },
          {
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 53,
            "name": "Boundary",
            "required": false,
            "valueType": "Boundary",
            "variadic": false
          }
        ],
        "outputs": [
          {
            "contract": {
              "producedPayloadType": 12
            },
            "direction": "Output",
            "id": 54,
            "name": "Boundary",
            "required": true,
            "valueType": "Boundary",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "enumValue": "Velocity Inlet",
            "id": 1,
            "intValue": 1,
            "type": "Enum"
          },
          {
            "floatValue": 0.0,
            "id": 2,
            "type": "Float"
          },
          {
            "floatValue": 0.0,
            "id": 3,
            "type": "Float"
          },
          {
            "floatValue": 0.2,
            "id": 4,
            "type": "Float"
          },
          {
            "enumValue": "Adiabatic",
            "id": 5,
            "intValue": 0,
            "type": "Enum"
          },
          {
            "floatValue": 5.0,
            "id": 6,
            "type": "Float"
          },
          {
            "floatValue": 0.0,
            "id": 7,
            "type": "Float"
          },
          {
            "floatValue": 0.0,
            "id": 8,
            "type": "Float"
          },
          {
            "floatValue": 20.0,
            "id": 9,
            "type": "Float"
          }
        ],
        "title": "Inlet Boundary",
        "typeId": "boundary_conditions",
        "x": 260,
        "y": 320
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 26,
        "inputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Remesh"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 55,
            "name": "Group",
            "required": true,
            "valueType": "None",
            "variadic": false
          },
          {
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 56,
            "name": "Boundary",
            "required": false,
            "valueType": "Boundary",
            "variadic": false
          }
        ],
        "outputs": [
          {
            "contract": {
              "producedPayloadType": 12
            },
            "direction": "Output",
            "id": 57,
            "name": "Boundary",
            "required": true,
            "valueType": "Boundary",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "enumValue": "Pressure Outlet",
            "id": 1,
            "intValue": 2,
            "type": "Enum"
          },
          {
            "floatValue": 0.0,
            "id": 2,
            "type": "Float"
          },
          {
            "floatValue": 0.0,
            "id": 3,
            "type": "Float"
          },
          {
            "floatValue": 0.0,
            "id": 4,
            "type": "Float"
          },
          {
            "enumValue": "Adiabatic",
            "id": 5,
            "intValue": 0,
            "type": "Enum"
          },
          {
            "floatValue": 5.0,
            "id": 6,
            "type": "Float"
          },
          {
            "floatValue": 0.0,
            "id": 7,
            "type": "Float"
          },
          {
            "floatValue": 0.0,
            "id": 8,
            "type": "Float"
          },
          {
            "floatValue": 20.0,
            "id": 9,
            "type": "Float"
          }
        ],
        "title": "Outlet Boundary",
        "typeId": "boundary_conditions",
        "x": 240,
        "y": 400
      },
      {
        "flags": {
          "displayEnabled": false,
          "frozen": false
        },
        "id": 22,
        "inputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Points"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Input",
            "id": 46,
            "name": "Geometry",
            "required": false,
            "valueType": "None",
            "variadic": false
          }
        ],
        "outputs": [
          {
            "acceptedValueTypes": [
              "Mesh",
              "Points"
            ],
            "contract": {
              "producedPayloadType": 0
            },
            "direction": "Output",
            "id": 47,
            "name": "Geometry",
            "required": true,
            "valueType": "None",
            "variadic": false
          }
        ],
        "parameters": [
          {
            "id": 1,
            "type": "Float",
            "floatValue": 0.0
          },
          {
            "id": 2,
            "type": "Float",
            "floatValue": 0.025
          },
          {
            "id": 3,
            "type": "Float",
            "floatValue": 0.0
          },
          {
            "id": 4,
            "type": "Float",
            "floatValue": 0.0
          },
          {
            "id": 5,
            "type": "Float",
            "floatValue": 0.0
          },
          {
            "id": 6,
            "type": "Float",
            "floatValue": 0.0
          },
          {
            "id": 7,
            "type": "Float",
            "floatValue": 1.0
          },
          {
            "id": 8,
            "type": "Float",
            "floatValue": 1.0
          },
          {
            "id": 9,
            "type": "Float",
            "floatValue": 1.0
          }
        ],
        "title": "Simulation Domain Transform",
        "typeId": "transform",
        "x": 140,
        "y": 160
      }
    ]
  },
  "version": 3,
  "viewport": {
    "axisLabelsVisible": true,
    "background": "image",
    "fov": 45,
    "lookAt": [
      -0.003367987461388111,
      0.03357924893498421,
      -0.00885432306677103
    ],
    "navigationCubeVisible": true,
    "orientation": [
      0.0725526437163353,
      0.8330982327461243,
      0.1126272901892662,
      -0.5366551280021667
    ],
    "orthographicHeight": 2,
    "panSpeed": 1,
    "projection": "perspective",
    "radius": 0.6337828040122986,
    "zoomSpeed": 1
  },
  "worldUnit": "m"
}
