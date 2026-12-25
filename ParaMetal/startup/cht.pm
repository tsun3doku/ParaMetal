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
                "id": 3,
                "toNode": 7,
                "toSocket": 11
            },
            {
                "fromNode": 2,
                "fromSocket": 2,
                "id": 4,
                "toNode": 4,
                "toSocket": 5
            },
            {
                "fromNode": 4,
                "fromSocket": 6,
                "id": 5,
                "toNode": 6,
                "toSocket": 9
            },
            {
                "fromNode": 6,
                "fromSocket": 10,
                "id": 6,
                "toNode": 8,
                "toSocket": 13
            },
            {
                "fromNode": 5,
                "fromSocket": 8,
                "id": 7,
                "toNode": 14,
                "toSocket": 24
            },
            {
                "fromNode": 6,
                "fromSocket": 10,
                "id": 8,
                "toNode": 14,
                "toSocket": 24
            },
            {
                "fromNode": 7,
                "fromSocket": 12,
                "id": 9,
                "toNode": 17,
                "toSocket": 30
            },
            {
                "fromNode": 8,
                "fromSocket": 14,
                "id": 10,
                "toNode": 17,
                "toSocket": 30
            },
            {
                "fromNode": 15,
                "fromSocket": 27,
                "id": 11,
                "toNode": 17,
                "toSocket": 31
            },
            {
                "fromNode": 16,
                "fromSocket": 28,
                "id": 12,
                "toNode": 17,
                "toSocket": 33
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
                "fromNode": 6,
                "fromSocket": 10,
                "id": 15,
                "toNode": 12,
                "toSocket": 20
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
                "fromNode": 12,
                "fromSocket": 21,
                "id": 18,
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
                "fromNode": 14,
                "fromSocket": 26,
                "id": 20,
                "toNode": 17,
                "toSocket": 29
            }
        ],
        "nextEdgeId": 21,
        "nextNodeId": 18,
        "nextSocketId": 35,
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
                        "stringValue": "../models/heatsink.obj",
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
                "y": 0
            },
            {
                "flags": {
                    "displayEnabled": false,
                    "frozen": false
                },
                "id": 2,
                "inputs": [],
                "outputs": [
                    {
                        "contract": {
                            "producedPayloadType": 1
                        },
                        "direction": "Output",
                        "id": 2,
                        "name": "Mesh",
                        "required": true,
                        "valueType": "Mesh",
                        "variadic": false
                    }
                ],
                "parameters": [
                    {
                        "id": 1,
                        "stringValue": "../models/heatsource_torus.obj",
                        "type": "String"
                    },
                    {
                        "enumValue": "Meters",
                        "id": 2,
                        "intValue": 0,
                        "type": "Enum"
                    }
                ],
                "title": "Source Model",
                "typeId": "model",
                "x": 100,
                "y": 0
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
                        "floatValue": 0,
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
                "title": "Receiver Transform",
                "typeId": "transform",
                "x": -100,
                "y": 80
            },
            {
                "flags": {
                    "displayEnabled": false,
                    "frozen": false
                },
                "id": 4,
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
                        "id": 5,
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
                        "id": 6,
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
                        "floatValue": -0.01,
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
                "title": "Source Transform",
                "typeId": "transform",
                "x": 100,
                "y": 80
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
                        "intValue": 1,
                        "type": "Int"
                    },
                    {
                        "floatValue": 20,
                        "id": 2,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0.005,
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
                "y": 160
            },
            {
                "flags": {
                    "displayEnabled": false,
                    "frozen": false
                },
                "id": 6,
                "inputs": [
                    {
                        "contract": {
                            "producedPayloadType": 0
                        },
                        "direction": "Input",
                        "id": 9,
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
                        "id": 10,
                        "name": "Remesh",
                        "required": true,
                        "valueType": "Remesh",
                        "variadic": false
                    }
                ],
                "parameters": [
                    {
                        "id": 1,
                        "intValue": 1,
                        "type": "Int"
                    },
                    {
                        "floatValue": 20,
                        "id": 2,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0.005,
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
                "title": "Source Remesh",
                "typeId": "remesh",
                "x": 100,
                "y": 160
            },
            {
                "flags": {
                    "displayEnabled": false,
                    "frozen": false
                },
                "id": 7,
                "inputs": [
                    {
                        "contract": {
                            "producedPayloadType": 0
                        },
                        "direction": "Input",
                        "id": 11,
                        "name": "Remesh",
                        "required": true,
                        "valueType": "Remesh",
                        "variadic": false
                    }
                ],
                "outputs": [
                    {
                        "contract": {
                            "producedPayloadType": 4
                        },
                        "direction": "Output",
                        "id": 12,
                        "name": "HeatModel",
                        "required": true,
                        "valueType": "HeatModel",
                        "variadic": false
                    }
                ],
                "parameters": [
                    {
                        "enumValue": "Custom",
                        "id": 7,
                        "intValue": 2,
                        "type": "Enum"
                    },
                    {
                        "floatValue": 100,
                        "id": 1,
                        "type": "Float"
                    },
                    {
                        "floatValue": 1000,
                        "id": 2,
                        "type": "Float"
                    },
                    {
                        "floatValue": 5,
                        "id": 3,
                        "type": "Float"
                    },
                    {
                        "floatValue": 5,
                        "id": 4,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 10,
                        "type": "Float"
                    },
                    {
                        "boolValue": false,
                        "id": 11,
                        "type": "Bool"
                    },
                    {
                        "floatValue": 5,
                        "id": 12,
                        "type": "Float"
                    }
                ],
                "title": "Receiver Heat Model",
                "typeId": "heat_model",
                "x": -100,
                "y": 240
            },
            {
                "flags": {
                    "displayEnabled": false,
                    "frozen": false
                },
                "id": 8,
                "inputs": [
                    {
                        "contract": {
                            "producedPayloadType": 0
                        },
                        "direction": "Input",
                        "id": 13,
                        "name": "Remesh",
                        "required": true,
                        "valueType": "Remesh",
                        "variadic": false
                    }
                ],
                "outputs": [
                    {
                        "contract": {
                            "producedPayloadType": 4
                        },
                        "direction": "Output",
                        "id": 14,
                        "name": "HeatModel",
                        "required": true,
                        "valueType": "HeatModel",
                        "variadic": false
                    }
                ],
                "parameters": [
                    {
                        "enumValue": "Custom",
                        "id": 7,
                        "intValue": 2,
                        "type": "Enum"
                    },
                    {
                        "floatValue": 500,
                        "id": 1,
                        "type": "Float"
                    },
                    {
                        "floatValue": 1000,
                        "id": 2,
                        "type": "Float"
                    },
                    {
                        "floatValue": 5,
                        "id": 3,
                        "type": "Float"
                    },
                    {
                        "floatValue": 75,
                        "id": 4,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 10,
                        "type": "Float"
                    },
                    {
                        "boolValue": false,
                        "id": 11,
                        "type": "Bool"
                    },
                    {
                        "floatValue": 5,
                        "id": 12,
                        "type": "Float"
                    }
                ],
                "title": "Source Heat Model",
                "typeId": "heat_model",
                "x": 100,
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
                        "type": "Int",
                        "intValue": 30000
                    },
                    {
                        "id": 2,
                        "type": "Float",
                        "floatValue": 0.2
                    },
                    {
                        "id": 3,
                        "type": "Float",
                        "floatValue": 0.2
                    },
                    {
                        "id": 4,
                        "type": "Float",
                        "floatValue": 0.2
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
                "y": 0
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
                "y": 80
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
                "id": 12,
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
                        "id": 20,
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
                        "id": 21,
                        "name": "Points",
                        "required": true,
                        "valueType": "Points",
                        "variadic": false
                    }
                ],
                "parameters": [],
                "title": "Mesh Points",
                "typeId": "mesh_points",
                "x": 200,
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
                        "id": 9,
                        "type": "Float",
                        "floatValue": 1.516e-05
                    }
                ],
                "title": "Fluid",
                "typeId": "fluid",
                "x": 100,
                "y": 400
            },
            {
                "flags": {
                    "displayEnabled": false,
                    "frozen": false
                },
                "id": 16,
                "inputs": [],
                "outputs": [
                    {
                        "contract": {
                            "producedPayloadType": 12
                        },
                        "direction": "Output",
                        "id": 28,
                        "name": "Boundary",
                        "required": true,
                        "valueType": "Boundary",
                        "variadic": false
                    }
                ],
                "parameters": [
                    {
                        "enumValue": "Velocity Inlet",
                        "id": 100,
                        "intValue": 1,
                        "type": "Enum"
                    },
                    {
                        "floatValue": 0.1,
                        "id": 101,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 102,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 103,
                        "type": "Float"
                    },
                    {
                        "enumValue": "Adiabatic",
                        "id": 104,
                        "intValue": 0,
                        "type": "Enum"
                    },
                    {
                        "floatValue": 5,
                        "id": 105,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 106,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 107,
                        "type": "Float"
                    },
                    {
                        "floatValue": 20,
                        "id": 108,
                        "type": "Float"
                    },
                    {
                        "enumValue": "Pressure Outlet",
                        "id": 110,
                        "intValue": 2,
                        "type": "Enum"
                    },
                    {
                        "floatValue": 0,
                        "id": 111,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 112,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 113,
                        "type": "Float"
                    },
                    {
                        "enumValue": "Adiabatic",
                        "id": 114,
                        "intValue": 0,
                        "type": "Enum"
                    },
                    {
                        "floatValue": 5,
                        "id": 115,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 116,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 117,
                        "type": "Float"
                    },
                    {
                        "floatValue": 20,
                        "id": 118,
                        "type": "Float"
                    },
                    {
                        "enumValue": "No-Slip Wall",
                        "id": 120,
                        "intValue": 0,
                        "type": "Enum"
                    },
                    {
                        "floatValue": 0,
                        "id": 121,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 122,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 123,
                        "type": "Float"
                    },
                    {
                        "enumValue": "Adiabatic",
                        "id": 124,
                        "intValue": 0,
                        "type": "Enum"
                    },
                    {
                        "floatValue": 5,
                        "id": 125,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 126,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 127,
                        "type": "Float"
                    },
                    {
                        "floatValue": 20,
                        "id": 128,
                        "type": "Float"
                    },
                    {
                        "enumValue": "No-Slip Wall",
                        "id": 130,
                        "intValue": 0,
                        "type": "Enum"
                    },
                    {
                        "floatValue": 0,
                        "id": 131,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 132,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 133,
                        "type": "Float"
                    },
                    {
                        "enumValue": "Adiabatic",
                        "id": 134,
                        "intValue": 0,
                        "type": "Enum"
                    },
                    {
                        "floatValue": 5,
                        "id": 135,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 136,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 137,
                        "type": "Float"
                    },
                    {
                        "floatValue": 20,
                        "id": 138,
                        "type": "Float"
                    },
                    {
                        "id": 140,
                        "type": "Enum",
                        "enumValue": "No-Slip Wall",
                        "intValue": 0
                    },
                    {
                        "floatValue": 0,
                        "id": 141,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 142,
                        "type": "Float"
                    },
                    {
                        "id": 143,
                        "type": "Float",
                        "floatValue": 0
                    },
                    {
                        "enumValue": "Adiabatic",
                        "id": 144,
                        "intValue": 0,
                        "type": "Enum"
                    },
                    {
                        "floatValue": 5,
                        "id": 145,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 146,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 147,
                        "type": "Float"
                    },
                    {
                        "floatValue": 20,
                        "id": 148,
                        "type": "Float"
                    },
                    {
                        "id": 150,
                        "type": "Enum",
                        "enumValue": "No-Slip Wall",
                        "intValue": 0
                    },
                    {
                        "floatValue": 0,
                        "id": 151,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 152,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 153,
                        "type": "Float"
                    },
                    {
                        "enumValue": "Adiabatic",
                        "id": 154,
                        "intValue": 0,
                        "type": "Enum"
                    },
                    {
                        "floatValue": 5,
                        "id": 155,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 156,
                        "type": "Float"
                    },
                    {
                        "floatValue": 0,
                        "id": 157,
                        "type": "Float"
                    },
                    {
                        "floatValue": 20,
                        "id": 158,
                        "type": "Float"
                    }
                ],
                "title": "Boundary Conditions",
                "typeId": "boundary_conditions",
                "x": 100,
                "y": 480
            },
            {
                "flags": {
                    "displayEnabled": true,
                    "frozen": false
                },
                "id": 17,
                "inputs": [
                    {
                        "contract": {
                            "producedPayloadType": 0
                        },
                        "direction": "Input",
                        "id": 29,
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
                        "id": 30,
                        "name": "HeatModel",
                        "required": false,
                        "valueType": "HeatModel",
                        "variadic": true
                    },
                    {
                        "contract": {
                            "producedPayloadType": 0
                        },
                        "direction": "Input",
                        "id": 31,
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
                        "id": 32,
                        "name": "CFD",
                        "required": false,
                        "valueType": "Simulation",
                        "variadic": false
                    },
                    {
                        "contract": {
                            "producedPayloadType": 0
                        },
                        "direction": "Input",
                        "id": 33,
                        "name": "Boundary",
                        "required": true,
                        "valueType": "Boundary",
                        "variadic": false
                    }
                ],
                "outputs": [
                    {
                        "contract": {
                            "producedPayloadType": 6
                        },
                        "direction": "Output",
                        "id": 34,
                        "name": "Heat",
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
                        "boolValue": false,
                        "id": 2,
                        "type": "Bool"
                    },
                    {
                        "id": 3,
                        "intValue": 0,
                        "type": "Int"
                    },
                    {
                        "boolValue": true,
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
                        "id": 9,
                        "type": "Bool"
                    },
                    {
                        "boolValue": false,
                        "id": 32,
                        "type": "Bool"
                    },
                    {
                        "floatValue": 10,
                        "id": 34,
                        "type": "Float"
                    },
                    {
                        "floatValue": 1,
                        "id": 8,
                        "type": "Float"
                    },
                    {
                        "id": 10,
                        "intValue": 4294967295,
                        "type": "Int"
                    },
                    {
                        "floatValue": 10,
                        "id": 11,
                        "type": "Float"
                    },
                    {
                        "boolValue": true,
                        "id": 14,
                        "type": "Bool"
                    },
                    {
                        "boolValue": true,
                        "id": 15,
                        "type": "Bool"
                    },
                    {
                        "floatValue": 0.25,
                        "id": 16,
                        "type": "Float"
                    },
                    {
                        "id": 30,
                        "intValue": 100,
                        "type": "Int"
                    },
                    {
                        "floatValue": 0.003,
                        "id": 31,
                        "type": "Float"
                    }
                ],
                "title": "Ember",
                "typeId": "heat_solve",
                "x": 0,
                "y": 480
            }
        ]
    },
    "version": 2,
    "viewport": {
        "axisLabelsVisible": true,
        "background": "image",
        "fov": 45,
        "lookAt": [
            0.012192467227578163,
            0.018679918721318245,
            0.010785150341689587
        ],
        "navigationCubeVisible": true,
        "orientation": [
            0.24738621711730957,
            0.36523696780204773,
            -0.10132796317338943,
            0.8917033076286316
        ],
        "orthographicHeight": 2,
        "panSpeed": 1,
        "projection": "perspective",
        "radius": 0.5952379107475281,
        "zoomSpeed": 1
    },
    "worldUnit": "m"
}
